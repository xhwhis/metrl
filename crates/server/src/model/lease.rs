use std::collections::HashMap;
use std::time::{Duration, Instant};

use metrl_meta::{Lease, Store, View};
use metrl_telemetry::metric;
use metrl_types::{Generation, ModelId, ServerId};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::Workers;
use crate::model::{actor, end};

/// How long a lease runs past its last renewal.
const LEASE_TTL: Duration = Duration::from_secs(10);

const RENEW_INTERVAL: Duration = Duration::from_secs(3);

/// Bounds each renewal, so a frozen connection cannot hold leases past the
/// fence.
const RENEW_TIMEOUT: Duration = Duration::from_secs(2);

/// Without a renewal sent within this long, this server stops its actors.
/// A renewal sent earlier finishes before the lease it extends could lapse:
/// `FENCE_AFTER + RENEW_TIMEOUT < LEASE_TTL`.
const FENCE_AFTER: Duration = Duration::from_secs(7);

/// The actor running one owned model, at the generation it started with, or
/// the task ending it.
struct Actor {
    generation: Generation,
    /// Cancelled once a renewal reports the model's session ended; a running
    /// actor lets any Bind in flight record its trainer before ending it.
    ended: CancellationToken,
    handle: JoinHandle<()>,
}

/// Renews this server's leases, takes over the models handed to it and the
/// free or expired ones it ranks first for, and runs one actor per owned
/// model. On `shutdown` it stops them and releases its leases.
pub async fn own_models(
    server: ServerId, store: Store, view: View, workers: Workers, shutdown: CancellationToken,
) {
    let mut actors: HashMap<ModelId, Actor> = HashMap::new();
    // The generation each owned model last started an actor at here, so a
    // finished end task retried within the same generation is not counted as
    // acquiring the model again.
    let mut started: HashMap<ModelId, Generation> = HashMap::new();
    let mut renewed: Option<Instant> = None;
    // Set when this server stops its actors on the fence, so the next renewal
    // advances `generation` even if its lease has not lapsed yet and fences
    // any write still in flight from those stopped actors.
    let mut fenced = false;
    let mut interval = tokio::time::interval(RENEW_INTERVAL);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            // A renewal is never sent past the fence while actors still run.
            biased;
            () = fence(renewed) => {
                stop_all(&mut actors);
                renewed = None;
                fenced = true;
                continue;
            }
            () = shutdown.cancelled() => break,
            _ = interval.tick() => {}
        }
        // An owner runs tasks only from a fresh view. Without one it lets its
        // leases lapse, so a server whose change stream works takes over
        // instead of the models waiting on this one.
        if let Err(report) = view.ensure_fresh() {
            tracing::warn!(error = ?report, "change stream is stale; not renewing leases");
            continue;
        }
        // The lease runs from when the database applies the renewal, which
        // is after this.
        let sent = Instant::now();
        let renewal =
            tokio::time::timeout(RENEW_TIMEOUT, store.renew_leases(server, LEASE_TTL, fenced));
        // The fence also holds while a renewal is in flight, so actors stop at
        // `FENCE_AFTER` even when the renewal that would extend it stalls.
        let renewal = tokio::select! {
            biased;
            () = fence(renewed) => {
                stop_all(&mut actors);
                renewed = None;
                fenced = true;
                continue;
            }
            renewal = renewal => renewal,
        };
        let status = match renewal {
            Ok(Ok(leases)) => {
                renewed = Some(sent);
                fenced = false;
                reconcile(&mut actors, &mut started, leases, &store, &view, &workers);
                "ok"
            }
            Ok(Err(report)) => {
                tracing::warn!(error = ?report, "lease renewal failed");
                "failed"
            }
            Err(_) => {
                tracing::warn!("lease renewal timed out");
                "timeout"
            }
        };
        metrics::histogram!(metric::LEASE_RENEW_DURATION_SECONDS, "status" => status)
            .record(sent.elapsed());
        metrics::gauge!(metric::MODELS_OWNED).set(actors.len() as f64);
    }
    for (_, actor) in actors.drain() {
        actor.handle.abort();
    }
    metrics::gauge!(metric::MODELS_OWNED).set(0.0);
    // A write an actor sent before it stopped is fenced once the next owner
    // takes over.
    if let Err(report) = store.release_leases(server).await {
        tracing::warn!(error = ?report, "cannot release leases; they lapse instead");
    }
}

/// Resolves [`FENCE_AFTER`] after the last renewal was sent; never while no
/// renewal holds a lease.
async fn fence(renewed: Option<Instant>) {
    match renewed {
        Some(at) => {
            tokio::time::sleep_until(tokio::time::Instant::from_std(at + FENCE_AFTER)).await;
        }
        None => std::future::pending().await,
    }
}

fn stop_all(actors: &mut HashMap<ModelId, Actor>) {
    tracing::error!(
        models = actors.len(),
        "leases not renewed in time; stopping every model"
    );
    if !actors.is_empty() {
        metrics::counter!(metric::LEASE_FENCED_TOTAL).increment(1);
    }
    metrics::gauge!(metric::MODELS_OWNED).set(0.0);
    for (_, actor) in actors.drain() {
        actor.handle.abort();
    }
}

/// Keeps each actor whose generation still owns its model, stops the rest,
/// and starts an actor for every newly owned model, or a task that ends it
/// once its session ended. `started` holds the generation each owned model
/// last started an actor at.
fn reconcile(
    actors: &mut HashMap<ModelId, Actor>, started: &mut HashMap<ModelId, Generation>,
    leases: Vec<Lease>, store: &Store, view: &View, workers: &Workers,
) {
    use tracing::Instrument;
    let mut leases: HashMap<ModelId, Lease> = leases
        .into_iter()
        .map(|lease| (lease.model, lease))
        .collect();
    started.retain(|model, _| leases.contains_key(model));
    actors.retain(|model, actor| {
        let current = !actor.handle.is_finished()
            && leases
                .get(model)
                .is_some_and(|lease| lease.generation == actor.generation);
        if current {
            if let Some(lease) = leases.remove(model)
                && lease.ended
            {
                actor.ended.cancel();
            }
        } else {
            actor.handle.abort();
        }
        current
    });
    for (model, lease) in leases {
        // A generation this server has not run is one it acquired: the first
        // for a new model, any later one by taking the model over.
        if started.insert(model, lease.generation) != Some(lease.generation) {
            let kind = if lease.generation == Generation(1) {
                "new"
            } else {
                "takeover"
            };
            metrics::counter!(metric::LEASES_ACQUIRED_TOTAL, "kind" => kind).increment(1);
        }
        let span = tracing::info_span!("model", model_id = %model, generation = lease.generation.0);
        let generation = lease.generation;
        let ended = CancellationToken::new();
        let (store, view, workers) = (store.clone(), view.clone(), workers.clone());
        let handle = if lease.ended {
            ended.cancel();
            tokio::spawn(end::run(lease, store, view, workers).instrument(span))
        } else {
            tokio::spawn(actor::run(lease, store, view, workers, ended.clone()).instrument(span))
        };
        actors.insert(
            model,
            Actor {
                generation,
                ended,
                handle,
            },
        );
    }
}
