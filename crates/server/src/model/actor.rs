use std::ops::ControlFlow;
use std::time::{Instant, SystemTime};

use metrl_meta::{Lease, Store, View};
use metrl_scheduler::model::{self, Effect, Event, State};
use metrl_telemetry::metric;
use metrl_types::{ErrorCategory, Outcome};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::Workers;
use crate::model::dispatch::{self, Binding, Fail, Finished, Owner};
use crate::model::end;

struct Actor {
    owner: Owner,
    view: View,
    state: State,
    /// Taken by the running task and handed back when it finishes.
    binding: Option<Binding>,
    running: JoinSet<Finished>,
}

enum Stop {
    /// A newer generation owns the model.
    Fenced,
    /// The model's session ended, and any Bind in flight has recorded its
    /// trainer.
    Ended,
}

/// Runs the model's task log for the lease's generation. Returns once a
/// newer generation owns the model, or ends the model once `ended` is
/// cancelled; the lease supervisor aborts it sooner if the lease lapses.
pub(super) async fn run(
    lease: Lease, store: Store, mut view: View, workers: Workers, ended: CancellationToken,
) {
    tracing::info!(applied = lease.applied.0, "owning model");
    // The lease was taken before this instant. Until the view holds every
    // commit made before it, it may still show a task as pending that the
    // previous owner already failed, and running that task would change the
    // model behind a failure the user was told about.
    let acquired = Instant::now();
    while !view.applied_through(acquired) {
        view.changed().await;
    }
    if ended.is_cancelled() {
        end::finish(lease, store, view, workers).await;
        return;
    }
    let mut state = State::default();
    let acquired = Event::OwnershipAcquired {
        generation: lease.generation,
        applied: lease.applied,
    };
    let effects = model::on_event(&mut state, Instant::now(), acquired);
    let owner = Owner {
        lease,
        store,
        view: view.clone(),
        workers,
        ended: ended.clone(),
    };
    let binding = tokio::select! {
        biased;
        () = ended.cancelled() => {
            end::finish(owner.lease, owner.store, view, owner.workers).await;
            return;
        }
        binding = Binding::new(&owner) => binding,
    };
    let mut actor = Actor {
        binding: Some(binding),
        owner,
        view,
        state,
        running: JoinSet::new(),
    };
    let stop = match actor.apply(effects).await {
        ControlFlow::Break(stop) => stop,
        ControlFlow::Continue(()) => {
            loop {
                if let ControlFlow::Break(stop) = actor.next().await {
                    break stop;
                }
            }
        }
    };
    let fenced = match stop {
        Stop::Fenced => true,
        Stop::Ended => {
            match actor.binding {
                Some(binding) => !dispatch::record_unrecorded(&actor.owner, binding).await,
                None => false,
            }
        }
    };
    if fenced {
        tracing::info!("a newer generation owns the model");
        return;
    }
    end::finish(
        actor.owner.lease,
        actor.owner.store,
        actor.view,
        actor.owner.workers,
    )
    .await;
}

impl Actor {
    /// Feeds the log, then waits for and handles one wakeup.
    async fn next(&mut self) -> ControlFlow<Stop> {
        if self.owner.ended.is_cancelled() {
            let Some(finished) = self.running.join_next().await else {
                return ControlFlow::Break(Stop::Ended);
            };
            return match finished.expect("dispatch tasks are never aborted while the actor runs") {
                Finished::Executed { binding, .. } => {
                    self.binding = Some(binding);
                    ControlFlow::Break(Stop::Ended)
                }
                Finished::Ended => ControlFlow::Break(Stop::Ended),
                Finished::Fenced => ControlFlow::Break(Stop::Fenced),
            };
        }
        let effects = self.feed();
        self.apply(effects).await?;
        if self.owner.ended.is_cancelled() {
            return ControlFlow::Continue(());
        }
        let deadline = model::next_deadline(&self.state);
        tokio::select! {
            biased;
            () = self.owner.ended.cancelled(), if self.running.is_empty() => {
                ControlFlow::Break(Stop::Ended)
            }
            () = self.view.changed() => ControlFlow::Continue(()),
            Some(finished) = self.running.join_next() => {
                match finished.expect("dispatch tasks are never aborted while the actor runs") {
                    Finished::Executed { seq, binding } => {
                        self.binding = Some(binding);
                        let executed = Event::Executed {
                            seq,
                            generation: self.owner.lease.generation,
                        };
                        let effects = model::on_event(&mut self.state, Instant::now(), executed);
                        self.apply(effects).await
                    }
                    Finished::Ended => ControlFlow::Break(Stop::Ended),
                    Finished::Fenced => ControlFlow::Break(Stop::Fenced),
                }
            }
            () = async {
                match deadline {
                    Some(at) => tokio::time::sleep_until(tokio::time::Instant::from_std(at)).await,
                    None => std::future::pending().await,
                }
            } => {
                let effects = model::on_event(&mut self.state, Instant::now(), Event::Tick);
                self.apply(effects).await
            }
        }
    }

    /// Hands the scheduler every task the log holds after `applied`. Tasks
    /// repeat on every call; the scheduler ignores the ones it knows.
    fn feed(&mut self) -> Vec<Effect> {
        let tasks = self
            .view
            .tasks_after(self.owner.lease.model, self.state.applied());
        let now = SystemTime::now();
        tasks
            .into_iter()
            .flat_map(|task| {
                // Clocks of the servers that appended tasks may run ahead.
                let waited = now.duration_since(task.created_at).unwrap_or_default();
                let event = match task.outcome {
                    Some(Outcome::Failed { .. }) => {
                        Event::TaskFailed {
                            seq: task.seq,
                            waited,
                        }
                    }
                    // A task that already ran is dispatched again only after a
                    // takeover raced its commit; the worker returns the
                    // response it kept.
                    None | Some(_) => {
                        Event::TaskArrived {
                            seq: task.seq,
                            request: task.request,
                            waited,
                        }
                    }
                };
                model::on_event(&mut self.state, Instant::now(), event)
            })
            .collect()
    }

    async fn apply(&mut self, effects: Vec<Effect>) -> ControlFlow<Stop> {
        use tracing::Instrument;
        for effect in effects {
            if self.owner.ended.is_cancelled() {
                return ControlFlow::Continue(());
            }
            match effect {
                Effect::Execute { seq, request, .. } => {
                    let Some(task) = self.view.task(self.owner.lease.model, seq) else {
                        // Sweeps delete only applied tasks, so only a reset
                        // of the database removes this one; the model's lease
                        // goes with it.
                        tracing::warn!(seq = seq.0, "dispatched task is gone from the log");
                        continue;
                    };
                    let binding = self
                        .binding
                        .take()
                        .expect("the scheduler runs one task at a time");
                    let span = tracing::info_span!(
                        "task",
                        seq = seq.0,
                        request_id = %request.0,
                        kind = metric::task_kind(&task.input),
                        otel.status_code = tracing::field::Empty,
                    );
                    // Continues the submitter's trace, wherever it was taken.
                    if let Some(traceparent) = &task.trace_ctx {
                        metrl_telemetry::trace::set_parent(&span, traceparent);
                    }
                    self.running.spawn(
                        dispatch::execute(self.owner.clone(), task, binding).instrument(span),
                    );
                }
                Effect::Fail { seq, missing, .. } => {
                    let outcome = Outcome::Failed {
                        category: ErrorCategory::User,
                        message: format!(
                            "seq {} was never received; later requests cannot run before it",
                            missing.0
                        ),
                    };
                    match dispatch::fail(&self.owner, seq, &outcome).await {
                        Fail::Recorded => {}
                        Fail::Fenced => return ControlFlow::Break(Stop::Fenced),
                        Fail::Ended => return ControlFlow::Continue(()),
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }
}
