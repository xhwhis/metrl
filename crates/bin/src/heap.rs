//! jemalloc as the server's allocator, with heap profiling on. Under glibc
//! malloc, a server's per-thread arenas kept the memory it freed: over an hour
//! of load its RSS grew steadily while what it held stayed flat. ARCHITECTURE's
//! Operations records the measurements.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

#[global_allocator]
static ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// jemalloc reads its options from a `const char *` under this name, which a
/// reference to the first byte lays out as. Profiling samples an allocation
/// per 512 KiB on average, cheap enough to leave on, and the background thread
/// returns freed pages to the system on a timer rather than on later
/// allocations, which an idle server makes few of. `MALLOC_CONF` adds to and
/// overrides these.
#[unsafe(export_name = "malloc_conf")]
static MALLOC_CONF: &u8 =
    &b"prof:true,prof_active:true,lg_prof_sample:19,background_thread:true\0"[0];

/// Serves `/debug/pprof/heap`: the sampled allocations still live, as a
/// gzipped pprof profile with symbols, which `go tool pprof` reads.
pub(crate) fn router() -> axum::Router {
    axum::Router::new().route("/debug/pprof/heap", axum::routing::get(heap))
}

async fn heap() -> Response {
    let Some(ctl) = jemalloc_pprof::PROF_CTL.as_ref() else {
        return (StatusCode::NOT_FOUND, "heap profiling is off").into_response();
    };
    // One dump at a time; queued blocking dumps cannot be cancelled and would
    // hold up shutdown.
    let Ok(mut ctl) = Arc::clone(ctl).try_lock_owned() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            "a heap profile dump is already running",
        )
            .into_response();
    };
    // Writes the dump to a temporary file, then reads and symbolizes it.
    let dump = tokio::task::spawn_blocking(move || {
        let profile = ctl.dump_pprof();
        // Symbolizing caches the binary's parsed line tables, tens of MB that
        // would otherwise stay until the process exits. Cleared under the lock,
        // so it never drops the tables a next dump is symbolizing with.
        backtrace::clear_symbol_cache();
        drop(ctl);
        profile
    });
    match dump.await {
        // Served as `application/octet-stream`.
        Ok(Ok(profile)) => profile.into_response(),
        Ok(Err(error)) => {
            tracing::warn!(%error, "cannot dump the heap profile");
            (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response()
        }
        Err(error) => {
            tracing::warn!(%error, "cannot dump the heap profile");
            (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response()
        }
    }
}
