//! Sweeps: every server tries each interval, and the one that takes the lock
//! deletes expired tasks and checkpoints and the objects no row names.

use std::time::{Duration, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_config::SweepConfig;
use metrl_meta::Store;

use crate::ServerError;
use crate::error::DATABASE;

/// Sweeps every `interval`, starting one interval after the server
/// starts. Never returns.
pub async fn sweep(config: SweepConfig, store: Store, object: metrl_object::Store) {
    loop {
        tokio::time::sleep(Duration::from_secs(config.interval)).await;
        if let Err(report) = round(&config, &store, &object).await {
            tracing::warn!(error = ?report, "sweep failed");
        }
    }
}

async fn round(
    config: &SweepConfig, store: &Store, object: &metrl_object::Store,
) -> Result<(), Report<ServerError>> {
    let Some(mut sweep) = store.try_sweep().await.change_context(DATABASE)? else {
        return Ok(());
    };
    let ttl = Duration::from_secs(config.result_ttl);
    let tasks = sweep
        .delete_expired_tasks(ttl)
        .await
        .change_context(DATABASE)?;
    let retained = sweep.retained(ttl).await.change_context(DATABASE)?;
    let referenced = metrl_object::Referenced {
        keys: retained
            .tasks
            .iter()
            .flat_map(|task| {
                let input = metrl_object::task_input(&task.org, task.model, task.seq, task.request);
                [Some(input), task.output.clone()]
            })
            .flatten()
            .collect(),
        prefixes: retained
            .tasks
            .iter()
            .filter_map(|task| task.loaded.clone())
            .chain(retained.prefixes)
            .collect(),
    };
    // Objects are written before the rows that name them, so a younger one
    // may be named soon.
    let before = SystemTime::now()
        .checked_sub(Duration::from_secs(config.grace))
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let objects = object
        .sweep(&referenced, before)
        .await
        .change_context(ServerError::Unavailable("object store unavailable"));
    // After the objects, so that a checkpoint a load or a new model resolved
    // just before keeps its files until the next round, which sees the row
    // that names them. Even when deleting objects failed, so that one object
    // the store keeps refusing cannot keep expired checkpoints forever.
    let checkpoints = sweep
        .delete_expired_checkpoints()
        .await
        .change_context(DATABASE)?;
    let objects = objects?;
    tracing::info!(tasks, checkpoints, objects, "swept");
    Ok(())
}
