//! Sweeps: every server tries each interval, and the one that takes the lock
//! deletes the rows of dead servers, expired sessions, tasks, checkpoints,
//! and uploads, and the objects no row names.

use std::time::{Duration, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_config::SweepConfig;
use metrl_error::ErrorKind;
use metrl_meta::Store;
use metrl_types::ClusterId;

use crate::ServerError;
use crate::error::DATABASE;

/// Sweeps every `interval`, starting one interval after the server
/// starts. Never returns.
pub async fn sweep(
    config: SweepConfig, cluster: ClusterId, store: Store, object: metrl_object::Store,
) {
    loop {
        tokio::time::sleep(Duration::from_secs(config.interval.get())).await;
        if let Err(report) = round(&config, cluster, &store, &object).await {
            if report.current_context().kind == ErrorKind::Internal {
                tracing::error!(error = ?report, "sweep failed");
            } else {
                tracing::warn!(error = ?report, "sweep failed");
            }
        }
    }
}

async fn round(
    config: &SweepConfig, cluster: ClusterId, store: &Store, object: &metrl_object::Store,
) -> Result<(), Report<ServerError>> {
    let Some(mut sweep) = store.try_sweep().await.change_context(DATABASE)? else {
        return Ok(());
    };
    let ttl = Duration::from_secs(config.result_ttl.get());
    let grace = Duration::from_secs(config.grace);
    // Long past their last renewal, so a server or worker that only paused
    // records itself again first.
    let servers = sweep
        .delete_dead_servers(Duration::from_secs(600))
        .await
        .change_context(DATABASE)?;
    let workers = sweep
        .delete_dead_workers(Duration::from_secs(600))
        .await
        .change_context(DATABASE)?;
    let auto_checkpoints = sweep
        .delete_ended_auto_checkpoints()
        .await
        .change_context(DATABASE)?;
    let tasks = sweep
        .delete_expired_tasks(ttl)
        .await
        .change_context(DATABASE)?;
    let retired = sweep
        .delete_retired_prefixes(grace)
        .await
        .change_context(DATABASE)?;
    // Taken before reading retained rows so a slow snapshot query cannot eat
    // into `grace`: objects written within `grace` of the snapshot stay even
    // if their row commits after it.
    let before = SystemTime::now()
        .checked_sub(grace)
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let retained = sweep.retained(ttl).await.change_context(DATABASE)?;
    let referenced = metrl_object::Referenced {
        keys: retained
            .tasks
            .iter()
            .flat_map(|task| {
                let input = metrl_object::task_input(&task.org, task.model, task.seq, task.request);
                let routing =
                    metrl_object::task_routing(&task.org, task.model, task.seq, task.request);
                [Some(input), Some(routing), task.output.clone()]
            })
            .flatten()
            .collect(),
        prefixes: retained.prefixes.into_iter().collect(),
    };
    let objects = match object.sweep(cluster, &referenced, before).await {
        Ok(count) => Ok(count),
        Err(report) if report.current_context().kind == ErrorKind::PreconditionFailed => {
            Err(report.change_context(ServerError::internal("object store ownership check failed")))
        }
        Err(report) => Err(crate::training::object_store(report)),
    };
    // After the objects, so that a checkpoint a new model resolved, or the
    // save a sample resolved through a sampling session, just before keeps
    // its files until the next round, which sees the row that names them.
    // Even when deleting objects failed, so that one object the store keeps
    // refusing cannot keep expired rows forever.
    // Kept past their end, so retried finishes answer 200 and heartbeats
    // answer 410 instead of 404.
    let sessions = sweep
        .delete_expired_sessions(Duration::from_secs(600))
        .await
        .change_context(DATABASE)?;
    let checkpoints = sweep
        .delete_expired_checkpoints()
        .await
        .change_context(DATABASE)?;
    let sampler_clones = sweep
        .delete_expired_sampler_clones()
        .await
        .change_context(DATABASE)?;
    let uploads = sweep
        .delete_expired_uploads()
        .await
        .change_context(DATABASE)?;
    let models = sweep
        .delete_ended_models(ttl)
        .await
        .change_context(DATABASE)?;
    let weight_copies = sweep
        .delete_expired_weight_copies(ttl)
        .await
        .change_context(DATABASE)?;
    let objects = objects?;
    tracing::info!(
        servers,
        workers,
        auto_checkpoints,
        tasks,
        retired,
        sessions,
        checkpoints,
        sampler_clones,
        uploads,
        models,
        weight_copies,
        objects,
        "swept"
    );
    Ok(())
}
