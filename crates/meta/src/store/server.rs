//! The `servers` table: which servers run, where their peer service listens,
//! and which tag their sample request ids carry.

use std::time::{Duration, Instant};

use error_stack::{Report, ResultExt};
use metrl_types::ServerId;

use crate::{MetaError, Server, Store, store, view};

impl Store {
    /// Records this server as alive for `ttl`. False when another row holds
    /// `tag`.
    pub async fn insert_server(
        &self, id: ServerId, tag: u32, peer_addr: &str, ttl: Duration,
    ) -> Result<bool, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .execute(
                    include_str!("../../sql/insert_server.sql"),
                    &[&id.0, &i64::from(tag), &peer_addr, &ttl.as_secs_f64()],
                )
                .await
                .change_context(MetaError::QUERY)
                .map(|inserted| inserted > 0)
        })
        .await
    }

    /// Keeps this server alive for `ttl` from now. False when its row is
    /// gone, as after a sweep took it for a dead server's.
    pub async fn extend_server(
        &self, id: ServerId, ttl: Duration,
    ) -> Result<bool, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .execute(
                    include_str!("../../sql/extend_server.sql"),
                    &[&id.0, &ttl.as_secs_f64()],
                )
                .await
                .change_context(MetaError::QUERY)
                .map(|extended| extended > 0)
        })
        .await
    }

    /// The server whose sample request ids carry `tag`, if its row remains.
    pub async fn server_by_tag(&self, tag: u32) -> Result<Option<Server>, Report<MetaError>> {
        let client = self.client().await?;
        let at = Instant::now();
        client
            .query_opt(
                include_str!("../../sql/select_server_by_tag.sql"),
                &[&i64::from(tag)],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(|row| view::scanned_server(row, at))
            .transpose()
    }

    pub async fn delete_server(&self, id: ServerId) -> Result<(), Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .execute(include_str!("../../sql/delete_server.sql"), &[&id.0])
                .await
                .change_context(MetaError::QUERY)
                .map(|_| ())
        })
        .await
    }
}
