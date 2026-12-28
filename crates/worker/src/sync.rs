//! Synchronization primitives switched to Shuttle only under
//! `cfg(all(test, shuttle))`, so normal builds use `parking_lot` and `tokio`
//! directly with no runtime overhead.

#[cfg(not(all(test, shuttle)))]
pub(crate) use parking_lot::Mutex;
#[cfg(all(test, shuttle))]
pub(crate) use shuttle_tokio::sync::{
    Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard, OwnedMutexGuard, oneshot, watch,
};
#[cfg(all(test, shuttle))]
pub(crate) use shuttle_tokio::task::{JoinHandle, spawn};
#[cfg(all(test, shuttle))]
pub(crate) use shuttle_tokio::time::timeout;
#[cfg(not(all(test, shuttle)))]
pub(crate) use tokio::sync::{
    Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard, OwnedMutexGuard, oneshot, watch,
};
#[cfg(not(all(test, shuttle)))]
pub(crate) use tokio::task::{JoinHandle, spawn};
#[cfg(not(all(test, shuttle)))]
pub(crate) use tokio::time::timeout;

/// Runs CPU-bound work off the async reactor in normal builds, and inline under
/// Shuttle where OS threads are outside the deterministic scheduler.
#[cfg(not(all(test, shuttle)))]
pub(crate) async fn spawn_blocking<F, R>(work: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .expect("blocking worker task must not panic")
}

#[cfg(all(test, shuttle))]
pub(crate) async fn spawn_blocking<F, R>(work: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    shuttle::future::yield_now().await;
    let out = work();
    shuttle::future::yield_now().await;
    out
}

/// Thin adapter around `shuttle::sync::Mutex` exposing `parking_lot::Mutex`'s
/// non-poisoning `.lock()` so callers stay identical across builds.
#[cfg(all(test, shuttle))]
#[derive(Default)]
pub(crate) struct Mutex<T>(shuttle::sync::Mutex<T>);

#[cfg(all(test, shuttle))]
impl<T> Mutex<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(shuttle::sync::Mutex::new(value))
    }

    pub(crate) fn lock(&self) -> shuttle::sync::MutexGuard<'_, T> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
