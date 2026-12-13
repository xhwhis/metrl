//! Orgs, their quotas, and their API keys, which `metrl-server org` and
//! `metrl-server key` write. Servers learn of each change through CDC, so a
//! revoked key or updated quota takes effect once it reaches their views.

use std::time::SystemTime;

use error_stack::{Report, ResultExt};
use metrl_types::{KeyHash, OrgId};

use crate::view::Columns;
use crate::{MetaError, Quotas, Store};

/// A stored API key: only its hash is kept.
#[derive(Clone, Debug)]
pub struct ApiKey {
    pub hash: KeyHash,
    pub org: OrgId,
    pub created_at: SystemTime,
}

impl Store {
    /// Sets every quota of the org, creating the org if needed.
    pub async fn set_quotas(&self, org: &OrgId, quotas: Quotas) -> Result<(), Report<MetaError>> {
        // Quotas are stored as integer; clap bounds the values.
        let stored = |value: u32| value as i32;
        self.client()
            .await?
            .execute(
                include_str!("../../sql/set_quotas.sql"),
                &[
                    &org.0,
                    &stored(quotas.weight),
                    &quotas.max_models.map(stored),
                    &stored(quotas.max_pending_per_model),
                    &quotas.max_sampling_inflight.map(stored),
                ],
            )
            .await
            .change_context(MetaError::QUERY)
            .map(|_| ())
    }

    /// Creates the org if needed and stores the key's hash.
    pub async fn create_api_key(&self, org: &OrgId, key: KeyHash) -> Result<(), Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(include_str!("../../sql/insert_org.sql"), &[&org.0])
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../../sql/insert_api_key.sql"),
                &[&key.0.as_slice(), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        transaction.commit().await.change_context(MetaError::QUERY)
    }

    /// The keys of `org`, or of every org, oldest first within each org.
    pub async fn list_api_keys(
        &self, org: Option<&OrgId>,
    ) -> Result<Vec<ApiKey>, Report<MetaError>> {
        let rows = self
            .client()
            .await?
            .query(
                include_str!("../../sql/list_api_keys.sql"),
                &[&org.map(|org| org.0.as_str())],
            )
            .await
            .change_context(MetaError::QUERY)?;
        rows.iter()
            .map(|row| {
                Ok(ApiKey {
                    hash: crate::view::key_hash(row)?,
                    org: OrgId(Columns::get(row, "org_id")?),
                    created_at: Columns::get(row, "created_at")?,
                })
            })
            .collect()
    }

    /// Deletes the key with this hash; false when there was none.
    pub async fn delete_api_key(&self, key: KeyHash) -> Result<bool, Report<MetaError>> {
        let deleted = self
            .client()
            .await?
            .execute(
                include_str!("../../sql/delete_api_key.sql"),
                &[&key.0.as_slice()],
            )
            .await
            .change_context(MetaError::QUERY)?;
        Ok(deleted > 0)
    }
}
