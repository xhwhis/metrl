//! Per-model slot table, bound trainer metadata, and upload state tracked
//! across task retries.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use error_stack::Report;
use metrl_proto::worker::{self, ExecuteResponse};
use metrl_telemetry::metric;
use metrl_types::{Generation, ModelId, Seq};

use crate::sync::{self, AsyncMutex, Mutex, OwnedMutexGuard};
use crate::{WorkerError, adapter};

/// The server's worker client gives up after 30 seconds. A call that waits
/// longer for the model's slot answers `Unavailable` before then, so the
/// server retries instead of holding the call. Engine calls are never cut
/// short: an abandoned call keeps running in the engine, so the slot stays
/// held until it returns and a retry finds its response.
pub(super) const SLOT_WAIT: Duration = Duration::from_secs(25);

pub(super) type Slot = Arc<AsyncMutex<Option<Bound>>>;

struct SlotEntry {
    slot: Slot,
    /// Highest generation accepted for this model while its slot lives in the
    /// map, readable under the outer short lock so background checkpoint
    /// flushes never need a racy `try_lock()` to detect supersession.
    generation: Option<Generation>,
}

impl SlotEntry {
    fn new() -> Self {
        Self {
            slot: Arc::default(),
            generation: None,
        }
    }
}

/// Per-model slot table. The outer lock only finds a model's slot; the slot's
/// own lock is held across engine calls. A slot stays while it holds state or
/// a call waits for it.
#[derive(Default)]
pub(super) struct Slots(Mutex<HashMap<ModelId, SlotEntry>>);

impl Slots {
    /// The model's slot, added empty if the model has none.
    pub(super) fn slot(&self, model: ModelId) -> Slot {
        let mut models = self.0.lock();
        let slot = Arc::clone(&models.entry(model).or_insert_with(SlotEntry::new).slot);
        metrics::gauge!(metric::TRAINER_MODELS).set(models.len() as f64);
        slot
    }

    /// The slot of a model this worker may hold state for. A model without
    /// one was never bound here, or was released.
    pub(super) fn bound_slot(&self, model: ModelId) -> Result<Slot, Report<WorkerError>> {
        self.0
            .lock()
            .get(&model)
            .map(|entry| Arc::clone(&entry.slot))
            .ok_or_else(|| Report::new(WorkerError::unbound()))
    }

    pub(super) async fn hold(
        &self, model: ModelId, slot: Slot,
    ) -> Result<Held<'_>, Report<WorkerError>> {
        let mut waiting = Waiting {
            models: self,
            model,
            slot: Some(Arc::clone(&slot)),
        };
        let guard = sync::timeout(SLOT_WAIT, slot.lock_owned())
            .await
            .map_err(|error| Report::new(WorkerError::unavailable()).attach(error))?;
        Ok(Held {
            models: self,
            model,
            guard: Some(guard),
            slot: waiting.slot.take(),
        })
    }

    /// Records the highest accepted generation for `model` under the outer
    /// short lock before any slow `Bind` rebuild or checkpoint cancellation.
    pub(super) fn record_generation(&self, model: ModelId, generation: Generation) {
        let mut models = self.0.lock();
        if let Some(entry) = models.get_mut(&model) {
            entry.generation = Some(
                entry
                    .generation
                    .map_or(generation, |prev| prev.max(generation)),
            );
        }
    }

    /// Highest generation accepted for `model` while its slot is present,
    /// without attempting to lock the model's async execution mutex.
    pub(super) fn generation(&self, model: ModelId) -> Option<Generation> {
        self.0.lock().get(&model).and_then(|entry| entry.generation)
    }

    /// Drops `slot` under the map lock and removes the model's entry when no
    /// other call holds `slot` and it holds no state. Dropping the caller's
    /// handle under the lock guarantees the last caller to leave sees
    /// `strong_count == 1`.
    fn prune(&self, model: ModelId, slot: Slot) {
        let mut models = self.0.lock();
        let ptr = Arc::as_ptr(&slot);
        drop(slot);
        let empty = models.get(&model).is_some_and(|entry| {
            Arc::as_ptr(&entry.slot) == ptr
                && Arc::strong_count(&entry.slot) == 1
                && entry.slot.try_lock().is_ok_and(|guard| guard.is_none())
        });
        if empty {
            models.remove(&model);
            metrics::gauge!(metric::TRAINER_MODELS).set(models.len() as f64);
        }
    }

    pub(super) fn held_models(&self) -> Vec<HeldModel> {
        self.0
            .lock()
            .iter()
            .filter_map(|(&model, entry)| {
                let guard = entry.slot.try_lock().ok()?;
                guard.as_ref().map(|bound| {
                    HeldModel {
                        model,
                        generation: bound.generation,
                        worker_epoch: bound.worker_epoch,
                    }
                })
            })
            .collect()
    }
}

/// A model's slot, held by one call. Dropping it drops the slot too once it
/// holds no state and no other call waits for it.
pub(super) struct Held<'a> {
    models: &'a Slots,
    model: ModelId,
    /// `Some` until [`Drop`] releases it before checking whether the slot is
    /// empty and unshared.
    guard: Option<OwnedMutexGuard<Option<Bound>>>,
    slot: Option<Slot>,
}

impl Held<'_> {
    pub(super) fn state(&mut self) -> &mut Option<Bound> {
        self.guard.as_mut().expect("held until Drop")
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let (Some(guard), Some(slot)) = (self.guard.take(), self.slot.take()) else {
            return;
        };
        // Even a call that leaves state behind prunes: a guard frees the lock
        // before its handle, so a Release that took the lock in between may
        // still have counted that handle and left the slot behind.
        drop(guard);
        self.models.prune(self.model, slot);
    }
}

/// Removes an empty, unshared slot if `hold` times out or is cancelled.
struct Waiting<'a> {
    models: &'a Slots,
    model: ModelId,
    slot: Option<Slot>,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.models.prune(self.model, slot);
        }
    }
}

/// A model whose trainer state this worker holds, with the generation and
/// binding epoch that bound it.
pub(crate) struct HeldModel {
    pub(crate) model: ModelId,
    pub(crate) generation: Generation,
    pub(crate) worker_epoch: u64,
}

/// A model whose trainer state lives on this worker.
pub(super) struct Bound {
    pub(super) generation: Generation,
    /// Per-generation binding epoch from the `Bind` that established or
    /// refreshed this state.
    pub(super) worker_epoch: u64,
    /// The org and weight that bound it, reused if registration reconciles an
    /// orphaned state.
    pub(super) tenant: worker::Tenant,
    /// Named in a saved adapter's config.
    pub(super) base: String,
    /// Tokens a datum may hold, as this worker serves the base.
    pub(super) max_context_length: u32,
    /// The last seq the state reflected when this worker created it.
    pub(super) start: Seq,
    /// The last task that ran, so a repeated call returns its response
    /// instead of applying it twice.
    pub(super) last: Option<Ran>,
}

impl Bound {
    /// The last seq the model's state reflects.
    pub(super) fn at(&self) -> Seq {
        self.last.as_ref().map_or(self.start, |last| last.seq)
    }
}

/// A task the engine ran, kept as soon as the engine returns so that nothing
/// after it can make a retry run the task again.
pub(super) struct Ran {
    pub(super) seq: Seq,
    pub(super) response: ExecuteResponse,
    pub(super) uploads: UploadState,
}

pub(super) struct Output {
    pub(super) key: String,
    pub(super) body: Bytes,
}

/// How a task's or auto checkpoint's object-store outputs are tracked across
/// retries. Keeping the full list until every file lands lets a retry past
/// [`upload_fresh`] rewrite from the first file before a sweep deletes earlier
/// ones.
pub(super) enum UploadState {
    /// No outputs to write (or dropped on replay or permanent rejection).
    None,
    /// Outputs not all written yet, in write order.
    Pending {
        outputs: Vec<Output>,
        next: usize,
        /// When `outputs[0]` started writing in the current pass.
        first_put: Option<Instant>,
    },
    /// Every output landed starting at `first_put`. `kept` holds the single
    /// forward-backward output so a stale repeat can rewrite it without
    /// running the engine again; saves leave it `None` and re-read the engine.
    Written {
        first_put: Instant,
        kept: Option<Output>,
    },
}

impl UploadState {
    pub(super) fn pending(outputs: Vec<Output>) -> Self {
        if outputs.is_empty() {
            Self::None
        } else {
            Self::Pending {
                outputs,
                next: 0,
                first_put: None,
            }
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum AfterUpload {
    /// Free output bytes once every file lands; stale repeats re-read the
    /// engine.
    Drop,
    /// Keep the single output after upload so a stale repeat can rewrite it
    /// without running the engine again.
    Keep,
}

pub(super) fn upload_fresh() -> Duration {
    // Chaos tests shorten the freshness window so a multi-file upload retry
    // crosses it in seconds instead of waiting minutes.
    fail::fail_point!("worker_upload_fresh_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map_or(metrl_config::UPLOAD_FRESH, Duration::from_millis)
    });
    metrl_config::UPLOAD_FRESH
}

/// A checkpoint's files as the outputs that write them under `prefix`.
pub(super) fn outputs(prefix: &str, files: Vec<adapter::File>) -> Vec<Output> {
    files
        .into_iter()
        .map(|file| {
            Output {
                key: format!("{prefix}{}", file.name),
                body: file.body,
            }
        })
        .collect()
}

pub(super) fn size_bytes(outputs: &[Output]) -> u64 {
    outputs.iter().map(|output| output.body.len() as u64).sum()
}

#[cfg(all(test, shuttle))]
mod shuttle_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use metrl_proto::worker;
    use metrl_types::{Generation, ModelId, Seq};

    use super::{Bound, Slots};

    fn sample_bound(generation: u64) -> Bound {
        Bound {
            generation: Generation(generation),
            worker_epoch: 1,
            tenant: worker::Tenant {
                org_id: "alpha".to_owned(),
                weight: 1,
            },
            base: "mock".to_owned(),
            max_context_length: 64,
            start: Seq(0),
            last: None,
        }
    }

    struct ActiveGuard<'a>(&'a AtomicUsize);

    impl<'a> ActiveGuard<'a> {
        fn enter(active: &'a AtomicUsize) -> Self {
            assert_eq!(
                active.fetch_add(1, Ordering::SeqCst),
                0,
                "two calls held the same model slot at once"
            );
            Self(active)
        }
    }

    impl Drop for ActiveGuard<'_> {
        fn drop(&mut self) {
            assert_eq!(
                self.0.fetch_sub(1, Ordering::SeqCst),
                1,
                "active slot holder count changed while holding the slot"
            );
        }
    }

    /// Runs `body` inside `slots.hold(model, slot)` while checking no other
    /// task holds `model`'s slot at the same time.
    async fn run_in_slot(
        slots: &Slots, model: ModelId, slot: super::Slot, active: &AtomicUsize,
        body: impl FnOnce(&mut Option<Bound>),
    ) {
        if let Ok(mut held) = slots.hold(model, slot).await {
            // Declared after `held` so it decrements before `held` unlocks the
            // slot, even if this task is aborted at the yield point below.
            let _guard = ActiveGuard::enter(active);
            body(held.state());
            shuttle::future::yield_now().await;
        }
    }

    // Catches two callers entering the same model's slot at once after a
    // premature prune, and empty slots leaking in the map when Held::drop,
    // Release, timed-out Waiting::drop, and aborted waiters interleave.
    #[test]
    fn concurrent_slot_operations_never_overlap_or_leak_empty_slots() {
        let model: ModelId = "01955555-5555-7555-8555-555555555555:train:0"
            .parse()
            .expect("constant model id parses");
        shuttle::check_random(
            move || {
                shuttle::future::block_on(async move {
                    let slots = Arc::new(Slots::default());
                    let active = Arc::new(AtomicUsize::new(0));

                    let binder = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            let slot = slots.slot(model);
                            run_in_slot(&slots, model, slot, &active, |state| {
                                *state = Some(sample_bound(1));
                            })
                            .await;
                        })
                    };
                    let releaser = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            let slot = slots.slot(model);
                            run_in_slot(&slots, model, slot, &active, |state| {
                                *state = None;
                            })
                            .await;
                        })
                    };
                    let executor = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            drop(slots.held_models());
                            if let Ok(slot) = slots.bound_slot(model) {
                                run_in_slot(&slots, model, slot, &active, |state| {
                                    if let Some(bound) = state.as_mut() {
                                        bound.generation = Generation(2);
                                    }
                                })
                                .await;
                            }
                        })
                    };
                    let cancelled = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            let slot = slots.slot(model);
                            run_in_slot(&slots, model, slot, &active, |_| {}).await;
                        })
                    };
                    let abort = cancelled.abort_handle();
                    let aborter = shuttle::future::spawn(async move { abort.abort() });
                    let timer = shuttle::future::spawn(async move {
                        shuttle_tokio::time::trigger_timeouts(|_| true);
                    });

                    binder.await.expect("binder must complete");
                    releaser.await.expect("releaser must complete");
                    executor.await.expect("executor must complete");
                    drop(cancelled.await);
                    aborter.await.expect("aborter must complete");
                    timer.await.expect("timer must complete");

                    shuttle_tokio::time::clear_triggers();
                    // Before releasing any still-bound model, no empty slot may
                    // linger in the map once all concurrent callers finished.
                    {
                        let map = slots.0.lock();
                        for entry in map.values() {
                            assert!(
                                entry.slot.try_lock().is_ok_and(|guard| guard.is_some()),
                                "empty slot leaked in map while no call waited on it"
                            );
                        }
                    }
                    if let Ok(slot) = slots.bound_slot(model) {
                        let mut held = slots
                            .hold(model, slot)
                            .await
                            .expect("final cleanup holds the slot without timeouts");
                        *held.state() = None;
                    }
                    assert!(
                        slots.0.lock().is_empty(),
                        "empty slot remained in map after all calls finished"
                    );
                    assert!(
                        slots.held_models().is_empty(),
                        "released model still appeared in held_models"
                    );
                });
            },
            500,
        );
    }
}
