//! Cluster ownership of an object store root and deleting objects that no
//! Postgres row names.

use std::collections::HashSet;
use std::time::SystemTime;

use bytes::Bytes;
use error_stack::{Report, ResultExt};
use metrl_types::ClusterId;
use object_store::path::Path;
use object_store::{PutMode, PutOptions, PutPayload};

use crate::{ObjectError, Store, store};

/// Marker object at the object store root naming the database that owns
/// `orgs/`. Outside `orgs/`, so sweeps never delete it.
const CLUSTER_MARKER: &str = "cluster";

/// Upper bound on the marker object size (a canonical UUID is 36 ASCII bytes)
/// so a misconfigured bucket holding a large unrelated `cluster` object fails
/// before buffering it into memory.
const MAX_CLUSTER_MARKER_BYTES: u64 = 128;

/// The objects a sweep keeps: whole keys, and prefixes ending in `/` whose
/// files it keeps.
#[derive(Debug)]
pub struct Referenced {
    pub keys: HashSet<String>,
    pub prefixes: HashSet<String>,
}

impl Referenced {
    fn holds(&self, key: &str) -> bool {
        self.keys.contains(key)
            || key.match_indices('/').any(|(at, _)| {
                key.get(..=at)
                    .is_some_and(|prefix| self.prefixes.contains(prefix))
            })
    }
}

fn check_owner(actual: ClusterId, expected: ClusterId) -> Result<(), Report<ObjectError>> {
    if actual == expected {
        return Ok(());
    }
    Err(Report::new(ObjectError::OWNER).attach(format!(
        "object store belongs to cluster {actual}, not {expected}; use a dedicated bucket or \
         URL prefix (for example s3://bucket/prefix)"
    )))
}

impl Store {
    async fn read_owner(&self) -> Result<Option<ClusterId>, Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        let result = match self.objects.get(&Path::from(CLUSTER_MARKER)).await {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(store::report(error)).attach("read cluster marker"),
        };
        if result.meta.size > MAX_CLUSTER_MARKER_BYTES {
            return Err(Report::new(ObjectError::OWNER).attach(format!(
                "cluster marker is {} bytes, expected a UUID",
                result.meta.size
            )));
        }
        let bytes = result
            .bytes()
            .await
            .map_err(store::report)
            .attach("read cluster marker")?;
        let text = std::str::from_utf8(&bytes)
            .change_context(ObjectError::OWNER)
            .attach("cluster marker is not valid UTF-8")?;
        let owner = text
            .trim()
            .parse::<ClusterId>()
            .change_context(ObjectError::OWNER)
            .attach("cluster marker is not a valid cluster id")?;
        Ok(Some(owner))
    }

    async fn has_org_objects(&self) -> Result<bool, Report<ObjectError>> {
        use futures_util::StreamExt;
        match self.objects.list(Some(&Path::from("orgs"))).next().await {
            Some(Ok(_)) => Ok(true),
            Some(Err(error)) => Err(store::report(error)).attach("list orgs/"),
            None => Ok(false),
        }
    }

    /// Claims this object store root for `cluster`, or verifies it already
    /// belongs to `cluster`. Refuses when the marker names another cluster, or
    /// when `orgs/` already contains objects without a marker.
    pub async fn claim(&self, cluster: ClusterId) -> Result<(), Report<ObjectError>> {
        if let Some(owner) = self.read_owner().await? {
            return check_owner(owner, cluster);
        }
        if self.has_org_objects().await? {
            // Another replica of this cluster may have claimed the store and
            // written into `orgs/` after our initial marker read returned
            // NotFound.
            if let Some(owner) = self.read_owner().await? {
                return check_owner(owner, cluster);
            }
            return Err(Report::new(ObjectError::OWNER).attach(format!(
                "object store already holds objects under orgs/ without a cluster marker; \
                 refusing to claim it for cluster {cluster}; use a dedicated bucket or URL \
                 prefix (for example s3://bucket/prefix), or write {cluster} to the store's \
                 `cluster` marker after verifying ownership"
            )));
        }
        let path = Path::from(CLUSTER_MARKER);
        let payload = PutPayload::from(Bytes::from(cluster.to_string()));
        match self
            .objects
            .put_opts(&path, payload, PutOptions::from(PutMode::Create))
            .await
        {
            Ok(_) => Ok(()),
            Err(object_store::Error::AlreadyExists { .. }) => {
                let owner = self.read_owner().await?.ok_or_else(|| {
                    Report::new(ObjectError::OWNER)
                        .attach("cluster marker disappeared during claim")
                })?;
                check_owner(owner, cluster)
            }
            Err(error) => Err(store::report(error)).attach("write cluster marker"),
        }
    }

    /// Deletes every object under `orgs/` last modified before `before` that
    /// `referenced` does not hold, after verifying the store's cluster marker
    /// belongs to `owner`. Returns how many it deleted.
    pub async fn sweep(
        &self, owner: ClusterId, referenced: &Referenced, before: SystemTime,
    ) -> Result<usize, Report<ObjectError>> {
        use futures_util::{StreamExt, TryStreamExt};
        let actual = self.read_owner().await?.ok_or_else(|| {
            Report::new(ObjectError::OWNER)
                .attach("object store has no cluster marker; refusing to sweep")
        })?;
        check_owner(actual, owner)?;
        let objects: Vec<_> = self
            .objects
            .list(Some(&Path::from("orgs")))
            .try_collect()
            .await
            .map_err(store::report)
            .attach("list orgs/")?;
        let garbage: Vec<_> = objects
            .into_iter()
            .filter(|object| {
                SystemTime::from(object.last_modified) < before
                    && !referenced.holds(object.location.as_ref())
            })
            .map(|object| Ok(object.location))
            .collect();
        let deleted: Vec<_> = self
            .objects
            .delete_stream(futures_util::stream::iter(garbage).boxed())
            .try_collect()
            .await
            .map_err(store::report)
            .attach("delete unreferenced objects")?;
        Ok(deleted.len())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::str::FromStr;
    use std::time::Duration;

    use metrl_config::ObjectConfig;
    use metrl_error::ErrorKind;

    use super::*;

    fn temp_store(name: &str) -> (PathBuf, Store) {
        let dir =
            std::env::temp_dir().join(format!("metrl-object-sweep-{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).expect("create temp store dir");
        let url = url::Url::from_directory_path(&dir).expect("directory path converts to file URL");
        let store = crate::open(&ObjectConfig {
            url: url.into(),
            endpoint: None,
            public_endpoint: None,
            region: None,
            access_key_id: None,
            secret_access_key: None,
        })
        .expect("local object store opens");
        (dir, store)
    }

    fn cluster_id(suffix: &str) -> ClusterId {
        ClusterId::from_str(&format!("00000000-0000-0000-0000-0000000000{suffix}"))
            .expect("valid test cluster id")
    }

    // Catches a second database claiming or sweeping another cluster's store,
    // or a fresh database claiming an unmarked bucket that already has org
    // data.
    #[tokio::test]
    async fn claim_and_sweep_enforce_cluster_ownership() {
        let (dir, store) = temp_store("ownership");
        let alpha = cluster_id("01");
        let beta = cluster_id("02");
        let empty = Referenced {
            keys: HashSet::new(),
            prefixes: HashSet::new(),
        };
        let future = SystemTime::now() + Duration::from_secs(60);

        // Pre-marker objects under `orgs/` block automatic claiming, and sweep
        // refuses without a marker.
        let key = "orgs/alpha/models/m/weights/r/g1/weights.safetensors";
        store
            .put(key, Bytes::from_static(b"weights"))
            .await
            .expect("seed legacy object");
        let err = store
            .claim(beta)
            .await
            .expect_err("database must not auto-claim unmarked non-empty store");
        assert_eq!(
            err.current_context().kind,
            ErrorKind::PreconditionFailed,
            "ownership conflict reports PreconditionFailed"
        );
        let err = store
            .sweep(beta, &empty, future)
            .await
            .expect_err("sweep must refuse when cluster marker is missing");
        assert_eq!(
            err.current_context().kind,
            ErrorKind::PreconditionFailed,
            "missing marker reports PreconditionFailed"
        );
        assert!(
            store.size(key).await.expect("head seeded object").is_some(),
            "refused sweep must preserve objects"
        );

        // Explicitly stamping the marker hands ownership to `alpha`.
        store
            .put(CLUSTER_MARKER, Bytes::from(alpha.to_string()))
            .await
            .expect("stamp cluster marker");
        store
            .claim(alpha)
            .await
            .expect("same cluster re-claims idempotently");

        // Another cluster cannot claim or sweep the store.
        let err = store
            .claim(beta)
            .await
            .expect_err("second cluster must not claim owned store");
        assert_eq!(
            err.current_context().kind,
            ErrorKind::PreconditionFailed,
            "wrong cluster reports PreconditionFailed"
        );
        let err = store
            .sweep(beta, &empty, future)
            .await
            .expect_err("second cluster must not sweep owned store");
        assert_eq!(
            err.current_context().kind,
            ErrorKind::PreconditionFailed,
            "wrong cluster sweep reports PreconditionFailed"
        );
        assert!(
            store.size(key).await.expect("head seeded object").is_some(),
            "wrong cluster sweep must leave objects intact"
        );

        // The owning cluster sweeps unreferenced objects while keeping the
        // marker.
        let deleted = store
            .sweep(alpha, &empty, future)
            .await
            .expect("owner sweeps unreferenced objects");
        assert_eq!(deleted, 1, "owner deletes the unreferenced object");
        assert!(
            store.size(key).await.expect("head swept object").is_none(),
            "swept object is removed"
        );
        assert!(
            store
                .size(CLUSTER_MARKER)
                .await
                .expect("head cluster marker")
                .is_some(),
            "sweep must never delete the cluster marker"
        );

        std::fs::remove_dir_all(&dir).expect("clean temp store dir");
    }

    // Catches oversized or corrupt markers bypassing validation and concurrent
    // startup claims racing on an empty store.
    #[tokio::test]
    async fn corrupt_markers_are_rejected_and_concurrent_claims_pick_one_winner() {
        let (dir, store) = temp_store("ownership-corrupt");
        let alpha = cluster_id("01");
        let beta = cluster_id("02");

        for bad in [
            Bytes::from_static(b"not-a-uuid"),
            Bytes::from_static(&[0xff, 0xfe]),
            Bytes::from(vec![b'a'; 256]),
        ] {
            store
                .put(CLUSTER_MARKER, bad)
                .await
                .expect("write corrupt marker");
            let err = store
                .claim(alpha)
                .await
                .expect_err("corrupt marker must fail claim");
            assert_eq!(
                err.current_context().kind,
                ErrorKind::PreconditionFailed,
                "corrupt marker reports PreconditionFailed"
            );
        }
        std::fs::remove_dir_all(&dir).expect("clean temp store dir");

        let (race_dir, race_store) = temp_store("ownership-race");
        let (a_res, b_res) = tokio::join!(race_store.claim(alpha), race_store.claim(beta));
        assert!(
            a_res.is_ok() ^ b_res.is_ok(),
            "exactly one cluster wins a concurrent claim on an empty store"
        );
        std::fs::remove_dir_all(&race_dir).expect("clean race temp store dir");
    }
}
