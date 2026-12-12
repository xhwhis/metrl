//! Deleting the objects that no Postgres row names.

use std::collections::HashSet;
use std::time::SystemTime;

use error_stack::{Report, ResultExt};
use object_store::path::Path;

use crate::{ObjectError, Store, store};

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

impl Store {
    /// Deletes every object under `orgs/` last modified before `before` that
    /// `referenced` does not hold. Returns how many it deleted.
    pub async fn sweep(
        &self, referenced: &Referenced, before: SystemTime,
    ) -> Result<usize, Report<ObjectError>> {
        use futures_util::{StreamExt, TryStreamExt};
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
