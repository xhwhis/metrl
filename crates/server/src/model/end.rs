use std::time::Instant;

use metrl_meta::{Lease, Store, View};
use metrl_proto::worker::{self, ReleaseRequest};
use metrl_types::{ErrorCategory, Outcome};
use tonic::Code;

use crate::Workers;

/// Ends a model whose session ended, after waiting for the view to hold every
/// commit made before this lease was taken. A step that fails returns, and the
/// lease supervisor runs this again at its next renewal.
pub(super) async fn run(lease: Lease, store: Store, mut view: View, workers: Workers) {
    // The lease was taken before this instant. Until the view holds every
    // commit made before it, it may not list the trainer yet, and a trainer
    // taken for gone would keep the model's state.
    let acquired = Instant::now();
    while !view.applied_through(acquired) {
        view.changed().await;
    }
    finish(lease, store, view, workers).await;
}

/// Ends a model whose view has already caught up to the lease: fails its
/// pending tasks, has its trainer drop the model's state, and records that, so
/// no server takes the model again.
pub(super) async fn finish(lease: Lease, store: Store, view: View, workers: Workers) {
    let outcome = Outcome::Failed {
        category: ErrorCategory::User,
        message: "the model's session ended".to_owned(),
    };
    let ended = match store.end_model(&lease, &outcome).await {
        Ok(Some(ended)) => ended,
        Ok(None) => return,
        Err(report) => {
            tracing::warn!(error = ?report, "cannot end the model");
            return;
        }
    };
    // Never bound to a trainer, or the trainer already released the model
    // since the renewal.
    let Some(trainer) = ended.worker else {
        if ended.marked {
            tracing::info!("ended the model");
        }
        return;
    };
    // A trainer no longer registered took the model's state with it.
    if let Some(mut live) = workers.get(trainer) {
        let org = lease.org();
        let request = ReleaseRequest {
            worker_id: live.id.0.to_string(),
            model_id: lease.model.to_string(),
            tenant: Some(worker::Tenant {
                org_id: org.0.clone(),
                weight: view.quotas(org).weight,
            }),
        };
        match live.client.release(request).await {
            Ok(_) => {}
            // Another worker answers at the trainer's address, so the trainer
            // is gone.
            Err(status) if status.code() == Code::FailedPrecondition => {}
            Err(status) => {
                tracing::warn!(%status, "cannot release the model's trainer state");
                return;
            }
        }
    }
    match store.record_released(&lease, trainer).await {
        Ok(true) => tracing::info!("ended the model"),
        Ok(false) => {}
        Err(report) => tracing::warn!(error = ?report, "cannot record the released model"),
    }
}
