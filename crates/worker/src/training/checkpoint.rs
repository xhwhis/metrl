//! Staged auto-checkpoint slots, typed cancellation signals, and background
//! upload error classification.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use error_stack::Report;
use metrl_types::{Generation, ModelId, Seq};

use super::slots::{HeldModel, SLOT_WAIT, Slots, UploadState};
use crate::sync::{self, AsyncMutex, AsyncMutexGuard, Mutex, watch};
use crate::{TrainingState, WorkerError};

/// Why a staged auto checkpoint was cancelled. Carrying the reason on the watch
/// channel guarantees active flushes report `ABORTED` on supersession without
/// probing a contended slot mutex.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CancelReason {
    /// A strictly newer lease generation bound or staged this model.
    Superseded,
    /// Same-generation rebuild, release, stale reconciliation, or replacement.
    Unbound,
}

pub(super) enum FlushError {
    /// Permanent encoding, staleness, or object-store failure.
    Rejected(Report<WorkerError>),
    /// Transient write failure or upload outlasted freshness; retryable.
    Retry(Report<WorkerError>),
    /// Background auto-checkpoint flush was superseded or released.
    Cancelled(CancelReason),
}

/// A staged auto-checkpoint snapshot and its background upload state, locked
/// independently of [`super::slots::Slots`] so subsequent `Execute` calls never
/// block on encoding or object-store uploads.
pub(super) struct CheckpointSlot {
    generation: Generation,
    worker_epoch: u64,
    seq: Seq,
    prefix: String,
    cancel: watch::Sender<Option<CancelReason>>,
    state: AsyncMutex<StagedCheckpoint>,
}

impl CheckpointSlot {
    pub(super) fn new(
        generation: Generation, worker_epoch: u64, seq: Seq, prefix: String, base: String,
        state: TrainingState,
    ) -> Arc<Self> {
        let (cancel, _) = watch::channel(None);
        Arc::new(Self {
            generation,
            worker_epoch,
            seq,
            prefix,
            cancel,
            state: AsyncMutex::new(StagedCheckpoint::Snapshot { base, state }),
        })
    }

    pub(super) fn prefix(&self) -> &str {
        &self.prefix
    }

    fn subscribe_cancel(&self) -> watch::Receiver<Option<CancelReason>> {
        self.cancel.subscribe()
    }

    fn cancel(&self, reason: CancelReason) {
        self.cancel.send_replace(Some(reason));
    }

    /// Acquires the checkpoint's state lock while racing against `cancelled`.
    pub(super) async fn lock_state(
        &self, cancelled: &mut watch::Receiver<Option<CancelReason>>,
    ) -> Result<AsyncMutexGuard<'_, StagedCheckpoint>, Report<WorkerError>> {
        let reason = *cancelled.borrow();
        if let Some(reason) = reason {
            return Err(cancel_error(reason));
        }
        tokio::select! {
            biased;
            reason = wait_cancelled(cancelled) => Err(cancel_error(reason)),
            guard = sync::timeout(SLOT_WAIT, self.state.lock()) => {
                guard.map_err(|error| Report::new(WorkerError::unavailable()).attach(error))
            }
        }
    }
}

pub(super) enum StagedCheckpoint {
    Snapshot { base: String, state: TrainingState },
    Uploading(UploadState),
    Failed,
}

pub(super) struct FlushTarget {
    pub(super) slot: Arc<CheckpointSlot>,
    pub(super) cancelled: watch::Receiver<Option<CancelReason>>,
}

/// Per-model map of the latest staged auto checkpoint. Entries are installed or
/// cancelled under the short map lock without ever waiting on an in-flight
/// upload's async lock.
#[derive(Default)]
pub(super) struct CheckpointSlots(Mutex<HashMap<ModelId, Arc<CheckpointSlot>>>);

impl CheckpointSlots {
    pub(super) fn has_newer(
        &self, model: ModelId, generation: Generation, worker_epoch: u64,
    ) -> bool {
        self.0
            .lock()
            .get(&model)
            .is_some_and(|slot| (slot.generation, slot.worker_epoch) > (generation, worker_epoch))
    }

    pub(super) fn matches(
        &self, model: ModelId, generation: Generation, worker_epoch: u64, seq: Seq, prefix: &str,
    ) -> bool {
        self.0.lock().get(&model).is_some_and(|slot| {
            slot.generation == generation
                && slot.worker_epoch == worker_epoch
                && slot.seq == seq
                && slot.prefix == prefix
        })
    }

    /// Looks up the staged checkpoint for `(generation, worker_epoch, seq,
    /// prefix)` and subscribes to its cancellation channel before any caller
    /// waits on `slot.lock_state`, so `send_replace` cancellations with 0 prior
    /// receivers are never missed.
    pub(super) fn lookup_for_flush(
        &self, slots: &Slots, model: ModelId, generation: Generation, worker_epoch: u64, seq: Seq,
        prefix: &str,
    ) -> Result<FlushTarget, Report<WorkerError>> {
        let Some(slot) = self.0.lock().get(&model).cloned() else {
            return Err(self.missing_error(slots, model, generation));
        };
        if slot.generation > generation {
            return Err(Report::new(WorkerError::superseded()));
        }
        if (slot.generation, slot.worker_epoch) != (generation, worker_epoch)
            || slot.seq != seq
            || slot.prefix != prefix
        {
            return Err(self.missing_error(slots, model, generation));
        }
        let cancelled = slot.subscribe_cancel();
        let reason = *cancelled.borrow();
        if let Some(reason) = reason {
            return Err(cancel_error(reason));
        }
        Ok(FlushTarget { slot, cancelled })
    }

    fn missing_error(
        &self, slots: &Slots, model: ModelId, generation: Generation,
    ) -> Report<WorkerError> {
        let newer_checkpoint = self
            .0
            .lock()
            .get(&model)
            .is_some_and(|slot| slot.generation > generation);
        let newer_bound = slots
            .generation(model)
            .is_some_and(|current| current > generation);
        if newer_checkpoint || newer_bound {
            Report::new(WorkerError::superseded())
        } else {
            Report::new(WorkerError::unbound())
        }
    }

    pub(super) fn held_models(&self) -> Vec<HeldModel> {
        self.0
            .lock()
            .iter()
            .map(|(&model, slot)| {
                HeldModel {
                    model,
                    generation: slot.generation,
                    worker_epoch: slot.worker_epoch,
                }
            })
            .collect()
    }

    pub(super) fn install(&self, model: ModelId, slot: Arc<CheckpointSlot>) {
        let next_gen = slot.generation;
        let previous = self.0.lock().insert(model, slot);
        if let Some(previous) = previous {
            let reason = if previous.generation < next_gen {
                CancelReason::Superseded
            } else {
                CancelReason::Unbound
            };
            previous.cancel(reason);
        }
    }

    pub(super) fn cancel_all(&self, model: ModelId, reason: CancelReason) {
        let previous = self.0.lock().remove(&model);
        if let Some(previous) = previous {
            previous.cancel(reason);
        }
    }

    /// Cancels any staged checkpoint belonging to a strictly older generation.
    pub(super) fn cancel_older_generation(&self, model: ModelId, generation: Generation) {
        let previous = {
            let mut map = self.0.lock();
            if map
                .get(&model)
                .is_some_and(|slot| slot.generation < generation)
            {
                map.remove(&model)
            } else {
                None
            }
        };
        if let Some(previous) = previous {
            previous.cancel(CancelReason::Superseded);
        }
    }

    /// Cancels any staged checkpoint at or older than `(generation,
    /// worker_epoch)` during a rebuild, tagging strictly older generations as
    /// `Superseded` and never cancelling a strictly newer generation or epoch.
    pub(super) fn cancel_for_rebuild(
        &self, model: ModelId, generation: Generation, worker_epoch: u64,
    ) {
        let previous = {
            let mut map = self.0.lock();
            if map.get(&model).is_some_and(|slot| {
                (slot.generation, slot.worker_epoch) <= (generation, worker_epoch)
            }) {
                map.remove(&model)
            } else {
                None
            }
        };
        if let Some(previous) = previous {
            let reason = if previous.generation < generation {
                CancelReason::Superseded
            } else {
                CancelReason::Unbound
            };
            previous.cancel(reason);
        }
    }

    pub(super) fn cancel_at_or_older(
        &self, model: ModelId, generation: Generation, worker_epoch: u64,
    ) {
        let previous = {
            let mut map = self.0.lock();
            if map.get(&model).is_some_and(|slot| {
                (slot.generation, slot.worker_epoch) <= (generation, worker_epoch)
            }) {
                map.remove(&model)
            } else {
                None
            }
        };
        if let Some(previous) = previous {
            previous.cancel(CancelReason::Unbound);
        }
    }

    pub(super) fn remove_if_same(&self, model: ModelId, slot: &Arc<CheckpointSlot>) {
        let mut map = self.0.lock();
        if map
            .get(&model)
            .is_some_and(|current| Arc::ptr_eq(current, slot))
        {
            map.remove(&model);
        }
    }
}

pub(super) fn cancel_error(reason: CancelReason) -> Report<WorkerError> {
    match reason {
        CancelReason::Superseded => Report::new(WorkerError::superseded()),
        CancelReason::Unbound => Report::new(WorkerError::unbound()),
    }
}

pub(super) async fn wait_cancelled(
    cancelled: &mut watch::Receiver<Option<CancelReason>>,
) -> CancelReason {
    match cancelled.wait_for(Option::is_some).await {
        Ok(guard) => guard.unwrap_or(CancelReason::Unbound),
        Err(_) => CancelReason::Unbound,
    }
}

/// Delay injected before encoding a staged auto checkpoint so tests can trigger
/// concurrent tasks, retries, or failovers while a flush is in flight.
pub(super) fn checkpoint_delay() -> Option<Duration> {
    fail::fail_point!("checkpoint_delay_ms", |value| {
        value
            .and_then(|raw| raw.parse::<u64>().ok())
            .map(Duration::from_millis)
    });
    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use metrl_types::{Generation, Seq};

    use super::CheckpointSlot;
    use crate::TrainingState;

    fn staged_slot(generation: u64, worker_epoch: u64) -> std::sync::Arc<CheckpointSlot> {
        CheckpointSlot::new(
            Generation(generation),
            worker_epoch,
            Seq(40),
            "orgs/alpha/checkpoints/0/".to_owned(),
            "mock".to_owned(),
            TrainingState {
                weights: BTreeMap::new(),
                optimizer: None,
            },
        )
    }

    // Catches orphaned checkpoints after a `state_dirty` drop not being
    // advertised in `held_models`, stale `Bind` cancelling a newer checkpoint,
    // or `cancel_at_or_older` failing to reclaim an orphaned checkpoint.
    #[cfg(not(shuttle))]
    #[test]
    fn orphaned_checkpoint_is_protected_from_stale_bind_and_cleared_on_release() {
        use super::CheckpointSlots;
        let model: metrl_types::ModelId = "01955555-5555-7555-8555-555555555555:train:0"
            .parse()
            .expect("constant model id parses");
        let checkpoints = CheckpointSlots::default();
        checkpoints.install(model, staged_slot(2, 2));

        let held = checkpoints.held_models();
        assert_eq!(held.len(), 1, "staged checkpoint appears in held_models");
        assert_eq!(held[0].generation, Generation(2), "generation preserved");
        assert_eq!(held[0].worker_epoch, 2, "worker_epoch preserved");

        assert!(
            checkpoints.has_newer(model, Generation(1), 9),
            "older generation must see newer staged checkpoint"
        );
        assert!(
            checkpoints.has_newer(model, Generation(2), 1),
            "older epoch in same generation must see newer staged checkpoint"
        );
        checkpoints.cancel_for_rebuild(model, Generation(1), 9);
        checkpoints.cancel_for_rebuild(model, Generation(2), 1);
        assert!(
            checkpoints.matches(
                model,
                Generation(2),
                2,
                Seq(40),
                "orgs/alpha/checkpoints/0/"
            ),
            "stale rebuild must never cancel a newer staged checkpoint"
        );

        checkpoints.cancel_at_or_older(model, Generation(2), 1);
        assert!(
            checkpoints.matches(
                model,
                Generation(2),
                2,
                Seq(40),
                "orgs/alpha/checkpoints/0/"
            ),
            "older epoch release_stale must not clear newer staged checkpoint"
        );
        checkpoints.cancel_at_or_older(model, Generation(2), 2);
        assert!(
            checkpoints.held_models().is_empty(),
            "matching release_stale clears orphaned staged checkpoint"
        );
    }

    #[cfg(shuttle)]
    mod shuttle_tests {
        use std::sync::Arc;

        use metrl_error::ErrorKind;
        use metrl_types::{Generation, ModelId, Seq};

        use super::staged_slot;
        use crate::sync;
        use crate::training::checkpoint::{self, CheckpointSlots, FlushTarget};
        use crate::training::slots::{Bound, Slots};

        // Catches lost cancellation signals when `watch::Sender` had 0
        // receivers, racing retries blocked on `slot.lock_state`, and
        // misclassifying a superseded flush as `FailedPrecondition` while a
        // newer `Bind` holds the model slot mutex. Drives the production
        // `lookup_for_flush` and `lock_state` methods directly under Shuttle
        // interleavings.
        #[test]
        fn superseded_flush_and_retry_always_report_fenced_while_bind_holds_slot() {
            let model: ModelId = "01955555-5555-7555-8555-555555555555:train:0"
                .parse()
                .expect("constant model id parses");
            let prefix = "orgs/alpha/checkpoints/0/";
            shuttle::check_random(
                move || {
                    shuttle::future::block_on(async move {
                        let slots = Arc::new(Slots::default());
                        let checkpoints = Arc::new(CheckpointSlots::default());
                        let initial = slots.slot(model);
                        slots.record_generation(model, Generation(1));
                        checkpoints.install(model, staged_slot(1, 1));
                        drop(initial);

                        let run_flush = |slots: Arc<Slots>, checkpoints: Arc<CheckpointSlots>| {
                            shuttle::future::spawn(async move {
                                let FlushTarget {
                                    slot,
                                    mut cancelled,
                                } = checkpoints.lookup_for_flush(
                                    &slots,
                                    model,
                                    Generation(1),
                                    1,
                                    Seq(40),
                                    prefix,
                                )?;
                                shuttle::future::yield_now().await;
                                let _guard = slot.lock_state(&mut cancelled).await?;
                                sync::spawn_blocking(|| ()).await;
                                let reason = *cancelled.borrow();
                                if let Some(reason) = reason {
                                    return Err(checkpoint::cancel_error(reason));
                                }
                                Ok(())
                            })
                        };

                        let flusher_a = run_flush(Arc::clone(&slots), Arc::clone(&checkpoints));
                        let flusher_b = run_flush(Arc::clone(&slots), Arc::clone(&checkpoints));

                        let binder = {
                            let (slots, checkpoints) =
                                (Arc::clone(&slots), Arc::clone(&checkpoints));
                            shuttle::future::spawn(async move {
                                let slot = slots.slot(model);
                                let mut held = slots
                                    .hold(model, slot)
                                    .await
                                    .expect("bind acquires slot without timeout");
                                slots.record_generation(model, Generation(2));
                                checkpoints.cancel_for_rebuild(model, Generation(2), 1);
                                shuttle::future::yield_now().await;
                                shuttle::future::yield_now().await;
                                *held.state() = Some(Bound {
                                    generation: Generation(2),
                                    worker_epoch: 1,
                                    tenant: metrl_proto::worker::Tenant {
                                        org_id: "alpha".to_owned(),
                                        weight: 1,
                                    },
                                    base: "mock".to_owned(),
                                    max_context_length: 64,
                                    start: Seq(0),
                                    last: None,
                                });
                            })
                        };

                        let res_a = flusher_a.await.expect("flusher A must complete");
                        let res_b = flusher_b.await.expect("flusher B must complete");
                        binder.await.expect("binder must complete");
                        for result in [res_a, res_b] {
                            if let Err(report) = result {
                                assert_eq!(
                                    report.current_context().kind,
                                    ErrorKind::Fenced,
                                    "superseded flush must report Fenced, never PreconditionFailed"
                                );
                            }
                        }
                    });
                },
                500,
            );
        }
    }
}
