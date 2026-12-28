use std::mem;
use std::ops::ControlFlow;
use std::time::Instant;

use metrl_meta::{Lease, Store, View};
use metrl_scheduler::model::{self, Effect, Event, State};
use metrl_telemetry::metric;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::Workers;
use crate::model::checkpoint::{self, CheckpointDone};
use crate::model::dispatch::{self, Binding, Finished, Owner};
use crate::model::end;

struct Actor {
    owner: Owner,
    view: View,
    state: State,
    /// Taken by the running task and handed back when it finishes.
    binding: Option<Binding>,
    running: JoinSet<Finished>,
    /// At most one background auto-checkpoint flush/record task in flight.
    checkpointing: JoinSet<CheckpointDone>,
    /// Steps covered by a background checkpoint that finished while `binding`
    /// was checked out by an in-flight task.
    pending_checkpoint_steps: usize,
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
    // The lease was taken before this instant. Waiting until the view holds
    // every commit made before it gives `Binding::new` every applied step
    // since the last auto checkpoint and ensures tasks that arrived right
    // before takeover are seen before any gap timer fires.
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
        checkpointing: JoinSet::new(),
        pending_checkpoint_steps: 0,
    };
    actor.apply(effects);
    let stop = loop {
        if let ControlFlow::Break(stop) = actor.next().await {
            break stop;
        }
    };
    actor.checkpointing.abort_all();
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
            self.checkpointing.abort_all();
            let Some(finished) = self.running.join_next().await else {
                return ControlFlow::Break(Stop::Ended);
            };
            return match finished.expect("dispatch tasks are never aborted while the actor runs") {
                Finished::Executed { binding, .. } => {
                    self.binding = Some(binding);
                    ControlFlow::Break(Stop::Ended)
                }
                Finished::MissingFailed { .. }
                | Finished::MissingArrived { .. }
                | Finished::Ended => ControlFlow::Break(Stop::Ended),
                Finished::Fenced => ControlFlow::Break(Stop::Fenced),
            };
        }
        let effects = self.feed();
        self.apply(effects);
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
            Some(done) = self.checkpointing.join_next(), if !self.checkpointing.is_empty() => {
                let done = done.expect("checkpoint tasks are never aborted while the actor runs");
                self.finish_checkpoint(done)
            }
            Some(finished) = self.running.join_next() => {
                let finished =
                    finished.expect("dispatch tasks are never aborted while the actor runs");
                self.finish_task(finished)
            }
            () = async {
                match deadline {
                    Some(at) => tokio::time::sleep_until(tokio::time::Instant::from_std(at)).await,
                    None => std::future::pending().await,
                }
            } => {
                let effects = model::on_event(&mut self.state, Instant::now(), Event::Tick);
                self.apply(effects);
                ControlFlow::Continue(())
            }
        }
    }

    fn finish_checkpoint(&mut self, done: CheckpointDone) -> ControlFlow<Stop> {
        match done {
            CheckpointDone::Saved { steps } => {
                if let Some(binding) = &mut self.binding {
                    binding.checkpoint_saved(steps);
                } else {
                    self.pending_checkpoint_steps =
                        self.pending_checkpoint_steps.saturating_add(steps);
                }
                ControlFlow::Continue(())
            }
            CheckpointDone::Failed | CheckpointDone::Ended => ControlFlow::Continue(()),
            CheckpointDone::Fenced => ControlFlow::Break(Stop::Fenced),
        }
    }

    fn finish_task(&mut self, finished: Finished) -> ControlFlow<Stop> {
        use tracing::Instrument;
        let event = match finished {
            Finished::Executed {
                seq,
                mut binding,
                checkpoint,
            } => {
                binding.checkpoint_saved(mem::take(&mut self.pending_checkpoint_steps));
                self.binding = Some(binding);
                if let Some(staged) = checkpoint {
                    let span = tracing::info_span!("auto_checkpoint", seq = staged.seq.0);
                    let tenant = dispatch::tenant(&self.owner);
                    self.checkpointing.spawn(
                        checkpoint::finish(
                            self.owner.lease.clone(),
                            self.owner.store.clone(),
                            self.owner.workers.clone(),
                            self.owner.ended.clone(),
                            tenant,
                            staged,
                        )
                        .instrument(span),
                    );
                }
                Event::Executed {
                    seq,
                    generation: self.owner.lease.generation,
                }
            }
            Finished::MissingFailed { seq } => {
                Event::MissingFailed {
                    seq,
                    generation: self.owner.lease.generation,
                }
            }
            Finished::MissingArrived { seq, request } => {
                Event::MissingArrived {
                    seq,
                    request,
                    generation: self.owner.lease.generation,
                }
            }
            Finished::Ended => return ControlFlow::Break(Stop::Ended),
            Finished::Fenced => return ControlFlow::Break(Stop::Fenced),
        };
        let effects = model::on_event(&mut self.state, Instant::now(), event);
        self.apply(effects);
        ControlFlow::Continue(())
    }

    /// Hands the scheduler every pending task the log holds after `applied`.
    /// Tasks repeat on every call; the scheduler ignores the ones it knows.
    /// Every recorded outcome on a live model advances `applied` in the same
    /// statement, so a task after `applied` with an outcome belongs to our
    /// in-flight task, a newer generation, or an ending model.
    fn feed(&mut self) -> Vec<Effect> {
        let tasks = self
            .view
            .tasks_after(self.owner.lease.model, self.state.applied());
        tasks
            .into_iter()
            .filter(|task| task.outcome.is_none())
            .flat_map(|task| {
                let waited = task.created_at.elapsed();
                let event = Event::TaskArrived {
                    seq: task.seq,
                    request: task.request,
                    waited,
                };
                model::on_event(&mut self.state, Instant::now(), event)
            })
            .collect()
    }

    fn apply(&mut self, effects: Vec<Effect>) {
        use tracing::Instrument;
        for effect in effects {
            if self.owner.ended.is_cancelled() {
                return;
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
                        dispatch::execute(
                            self.owner.clone(),
                            task,
                            binding,
                            !self.checkpointing.is_empty(),
                        )
                        .instrument(span),
                    );
                }
                Effect::FailMissing { seq, .. } => {
                    let span = tracing::info_span!("fail_missing", seq = seq.0);
                    self.running
                        .spawn(dispatch::fail_missing(self.owner.clone(), seq).instrument(span));
                }
            }
        }
    }
}
