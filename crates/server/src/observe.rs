//! Samples gauges that no request path updates on a schedule of its own.

use std::time::Duration;

use metrl_meta::View;
use metrl_telemetry::metric;
use tokio_util::sync::CancellationToken;

use crate::Sampling;

/// How often the gauges are sampled.
const INTERVAL: Duration = Duration::from_secs(5);

/// Reports the view's CDC lag and staleness and the samples this server holds
/// every [`INTERVAL`] until `stop`. Lag grows between heartbeats with no
/// code running, and samples finish and expire without a request, so a timer
/// reads them.
pub async fn observe(view: View, sampling: Sampling, stop: CancellationToken) {
    let mut ticks = tokio::time::interval(INTERVAL);
    loop {
        tokio::select! {
            () = stop.cancelled() => break,
            _ = ticks.tick() => {}
        }
        if let Some(lag) = view.lag() {
            metrics::gauge!(metric::CDC_LAG_SECONDS).set(lag.behind.as_secs_f64());
            metrics::gauge!(metric::VIEW_STALE).set(f64::from(u8::from(lag.stale)));
        }
        tokio::select! {
            () = stop.cancelled() => break,
            () = sampling.observe() => {}
        }
    }
}
