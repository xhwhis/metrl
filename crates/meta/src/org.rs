//! Orgs and their quotas.

use error_stack::{Report, ResultExt};
use metrl_types::OrgId;

use crate::{MetaError, Store};

/// An org's quotas, as `metrl-server org set-quotas` set them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quotas {
    /// Its share of each worker's engine calls while orgs wait for them.
    pub weight: u32,
    /// Models with a live session it may hold; `None` has no limit.
    pub max_models: Option<u32>,
    /// Pending tasks each of its models may hold.
    pub max_pending_per_model: u32,
    /// Samples it may run at once across the servers; `None` has no limit.
    pub max_sampling_inflight: Option<u32>,
}

impl Default for Quotas {
    /// The schema's defaults, which an org has until its quotas are set.
    fn default() -> Self {
        Self {
            weight: 1,
            max_models: None,
            max_pending_per_model: 64,
            max_sampling_inflight: None,
        }
    }
}

impl Store {
    /// Sets every quota of the org, creating the org if needed.
    pub async fn set_quotas(&self, org: &OrgId, quotas: Quotas) -> Result<(), Report<MetaError>> {
        // Quotas are stored as integer; clap bounds the values.
        let stored = |value: u32| value as i32;
        self.client()
            .await?
            .execute(
                include_str!("../sql/set_quotas.sql"),
                &[
                    &org.0,
                    &stored(quotas.weight),
                    &quotas.max_models.map(stored),
                    &stored(quotas.max_pending_per_model),
                    &quotas.max_sampling_inflight.map(stored),
                ],
            )
            .await
            .change_context(MetaError::Query)
            .map(|_| ())
    }
}
