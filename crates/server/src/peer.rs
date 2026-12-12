//! Cluster membership: each server records itself in `servers` under a unique
//! tag so peers know where to ask for its held samples.

use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_meta::Store;
use metrl_types::ServerId;
use tokio_util::sync::CancellationToken;

use crate::ServerError;
use crate::error::DATABASE;

/// How long a server's row says it is alive after each renewal.
const ALIVE_TTL: Duration = Duration::from_secs(30);

/// Between renewals. Every view applies each one, so they stay rare.
const RENEW_EVERY: Duration = Duration::from_secs(10);

/// Records this server in `servers` under a tag no other row holds, with
/// its peer address, and returns the tag.
pub async fn join(
    store: &Store, server: ServerId, peer_addr: &str,
) -> Result<u32, Report<ServerError>> {
    // Rows outlive their servers only until a sweep, so a few draws find a
    // free tag among 2^32.
    for _ in 0..8 {
        let tag = random_tag()?;
        let inserted = store
            .insert_server(server, tag, peer_addr, ALIVE_TTL)
            .await
            .change_context(DATABASE)
            .attach_with(|| format!("server {}", server.0))?;
        if inserted {
            return Ok(tag);
        }
    }
    Err(Report::new(ServerError::internal(
        "no free server tag after 8 draws",
    )))
}

fn random_tag() -> Result<u32, Report<ServerError>> {
    let mut bytes = [0_u8; 4];
    getrandom::fill(&mut bytes).map_err(|error| {
        Report::new(ServerError::internal("cannot draw a server tag")).attach(error.to_string())
    })?;
    Ok(u32::from_be_bytes(bytes))
}

/// Keeps this server's row alive until `shutdown`, then deletes it, so other
/// servers answer 410 for its samples at once instead of after its row
/// lapses. A row a sweep took for a dead server's is recorded again.
pub async fn stay(
    store: Store, server: ServerId, tag: u32, peer_addr: String, shutdown: CancellationToken,
) {
    loop {
        tokio::select! {
            () = shutdown.cancelled() => break,
            () = tokio::time::sleep(RENEW_EVERY) => {}
        }
        let renewed = match store.extend_server(server, ALIVE_TTL).await {
            Ok(true) => Ok(()),
            Ok(false) => {
                // Another server cannot hold the tag while this process does,
                // unless it drew it in the gap; then this one's samples would
                // be asked of it, so the insert reports that.
                store
                    .insert_server(server, tag, &peer_addr, ALIVE_TTL)
                    .await
                    .map(|inserted| {
                        if !inserted {
                            tracing::error!(tag, "another server took this server's tag");
                        }
                    })
            }
            Err(report) => Err(report),
        };
        if let Err(report) = renewed {
            tracing::warn!(error = ?report, "cannot renew this server's row");
        }
    }
    if let Err(report) = store.delete_server(server).await {
        tracing::warn!(error = ?report, "cannot delete this server's row");
    }
}
