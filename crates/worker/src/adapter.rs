//! A saved adapter in PEFT layout, as samplers load it. A checkpoint is
//! complete only once its `manifest.json` exists, so that file is written last.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Duration;

use bytes::Bytes;
use error_stack::Report;
use metrl_object::{ADAPTER_CONFIG, ADAPTER_MODEL, MANIFEST};
use serde::Deserialize;

use crate::sync::{self, JoinHandle, Mutex, watch};
use crate::{AdapterWeights, WorkerError, safetensors};

/// One file of a saved checkpoint, named relative to its prefix.
pub(crate) struct File {
    pub(crate) name: &'static str,
    pub(crate) body: Bytes,
}

/// The adapter's files in the order they must be written.
pub(crate) fn files(
    weights: &AdapterWeights, base: &str,
) -> Result<Vec<File>, Report<WorkerError>> {
    // JSON has no NaN or infinity.
    if !weights.alpha.is_finite() {
        return Err(Report::new(WorkerError::failed())
            .attach(format!("engine returned lora alpha {}", weights.alpha)));
    }
    let config =
        metrl_object::adapter_config(base, weights.rank, weights.alpha, &weights.target_modules);
    let manifest = metrl_object::adapter_manifest(base, weights.rank, weights.alpha);
    Ok(vec![
        File {
            name: ADAPTER_MODEL,
            body: safetensors::encode(&weights.tensors),
        },
        File {
            name: ADAPTER_CONFIG,
            body: Bytes::from(config),
        },
        File {
            name: MANIFEST,
            body: Bytes::from(manifest),
        },
    ])
}

#[derive(Deserialize)]
struct Config {
    r: u32,
    lora_alpha: f64,
    target_modules: Vec<String>,
}

/// The adapter saved under `prefix`. Its checkpoint row is committed only
/// after every file was written, so a missing or unreadable file is a failure,
/// not a save still in progress.
async fn load(
    object: &metrl_object::Store, prefix: &str,
) -> Result<AdapterWeights, Report<WorkerError>> {
    use error_stack::ResultExt;
    if let Some(delay) = download_delay() {
        tokio::time::sleep(delay).await;
    }
    #[cfg(all(test, shuttle))]
    shuttle::future::yield_now().await;
    let get = |name: &str| {
        let key = format!("{prefix}{name}");
        async move { object.get(&key).await.change_context(WorkerError::failed()) }
    };
    let (model, config) = tokio::try_join!(get(ADAPTER_MODEL), get(ADAPTER_CONFIG))?;
    decode(prefix, &model, &config)
}

/// A saved adapter that a sampler loads only on a cache miss.
#[derive(Clone)]
pub struct Adapter {
    pub(crate) prefix: String,
    pub(crate) object: metrl_object::Store,
    /// Downloaded before the worker gate when the cache missed; kept until the
    /// sample returns so concurrent misses in the burst share it.
    pub(crate) preloaded: Option<Arc<Preloaded>>,
}

impl Adapter {
    /// Names the adapter's files, which never change once saved, so engines
    /// may cache what `load` returns under it.
    pub fn key(&self) -> &str {
        &self.prefix
    }

    /// The weights already downloaded before the worker gate, if any.
    pub fn preloaded(&self) -> Option<AdapterWeights> {
        self.preloaded.as_ref().map(|loaded| loaded.weights())
    }

    /// Downloads and decodes the adapter's files, or returns the weights
    /// already downloaded before the gate.
    pub async fn load(&self) -> Result<AdapterWeights, Report<WorkerError>> {
        if let Some(weights) = self.preloaded() {
            return Ok(weights);
        }
        fetch(&self.object, &self.prefix).await
    }
}

/// Downloads, decodes, and meters the adapter saved under `prefix`.
async fn fetch(
    object: &metrl_object::Store, prefix: &str,
) -> Result<AdapterWeights, Report<WorkerError>> {
    use metrl_telemetry::metric;
    let loaded = load(object, prefix).await;
    let status = if loaded.is_ok() { "ok" } else { "error" };
    metrics::counter!(metric::ADAPTER_LOADS_TOTAL, "status" => status).increment(1);
    loaded
}

fn download_delay() -> Option<Duration> {
    // Chaos tests delay adapter downloads to prove they never hold a worker
    // gate place.
    fail::fail_point!("adapter_download_delay_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map(Duration::from_millis)
    });
    None
}

/// Shares in-flight adapter downloads across concurrent misses of the same
/// prefix before requests enter the worker gate. Holds only weak references so
/// nothing stays in Rust memory once those requests finish.
#[derive(Clone, Default)]
pub(crate) struct Downloads {
    entries: Arc<Mutex<HashMap<String, Weak<Entry>>>>,
}

/// A downloaded adapter held by a sample request from before the gate until
/// the call returns. Keeping it alive lets other requests in the same burst
/// reuse it while earlier ones wait in the gate.
pub(crate) struct Preloaded {
    weights: Arc<AdapterWeights>,
    _entry: Arc<Entry>,
}

impl Preloaded {
    fn weights(&self) -> AdapterWeights {
        (*self.weights).clone()
    }
}

#[derive(Clone)]
struct Failed {
    message: String,
}

type State = Option<Result<Arc<AdapterWeights>, Failed>>;

/// Aborts the background download task once every caller waiting on its entry
/// has dropped.
struct AbortOnDrop(JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct Entry {
    prefix: String,
    entries: Arc<Mutex<HashMap<String, Weak<Entry>>>>,
    state: watch::Receiver<State>,
    _task: AbortOnDrop,
}

impl Drop for Entry {
    fn drop(&mut self) {
        let mut entries = self.entries.lock();
        if entries
            .get(&self.prefix)
            .is_some_and(|weak| weak.strong_count() == 0)
        {
            entries.remove(&self.prefix);
        }
    }
}

impl Downloads {
    /// Downloads and decodes the adapter at `prefix`, sharing any download
    /// already running or still held by callers waiting in the gate.
    pub(crate) async fn get(
        &self, object: &metrl_object::Store, prefix: &str,
    ) -> Result<Arc<Preloaded>, Report<WorkerError>> {
        use error_stack::ResultExt;
        let entry = self.entry(object, prefix);
        let mut state = entry.state.clone();
        let outcome = state
            .wait_for(Option::is_some)
            .await
            .change_context(WorkerError::failed())
            .attach_with(|| format!("adapter download task stopped for {prefix}"))?
            .clone()
            .expect("wait_for returned only once the download finished");
        match outcome {
            Ok(weights) => {
                Ok(Arc::new(Preloaded {
                    weights,
                    _entry: entry,
                }))
            }
            Err(failed) => Err(Report::new(WorkerError::failed()).attach(failed.message)),
        }
    }

    fn entry(&self, object: &metrl_object::Store, prefix: &str) -> Arc<Entry> {
        use tracing::Instrument;
        let mut entries = self.entries.lock();
        if let Some(entry) = entries.get(prefix).and_then(Weak::upgrade) {
            return entry;
        }
        let (tx, rx) = watch::channel(None);
        let object = object.clone();
        let key = prefix.to_owned();
        let map = Arc::clone(&self.entries);
        let span = tracing::info_span!(
            parent: None,
            "download_adapter",
            key = key.as_str(),
            otel.status_code = tracing::field::Empty,
        );
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let downloading = span.clone();
        let entry = Arc::new_cyclic(|weak| {
            let weak = Weak::clone(weak);
            let task = sync::spawn(
                async move {
                    let loaded = fetch(&object, &key).await;
                    let outcome = match loaded {
                        Ok(weights) => Ok(Arc::new(weights)),
                        Err(report) => {
                            downloading.record("otel.status_code", "error");
                            // Drop a failed entry before waking waiters so the
                            // next request tries again instead of seeing it.
                            {
                                let mut entries = map.lock();
                                if entries
                                    .get(&key)
                                    .is_some_and(|stored| Weak::ptr_eq(stored, &weak))
                                {
                                    entries.remove(&key);
                                }
                            }
                            Err(Failed {
                                message: format!("{report:?}"),
                            })
                        }
                    };
                    tx.send_replace(Some(outcome));
                }
                .instrument(span),
            );
            Entry {
                prefix: prefix.to_owned(),
                entries: Arc::clone(&self.entries),
                state: rx,
                _task: AbortOnDrop(task),
            }
        });
        entries.insert(prefix.to_owned(), Arc::downgrade(&entry));
        entry
    }
}

/// The adapter whose files under `prefix` hold `model` and `config`.
pub(crate) fn decode(
    prefix: &str, model: &Bytes, config: &[u8],
) -> Result<AdapterWeights, Report<WorkerError>> {
    use error_stack::ResultExt;
    let config: Config = serde_json::from_slice(config)
        .change_context(WorkerError::failed())
        .attach_with(|| format!("parse {prefix}{ADAPTER_CONFIG}"))?;
    let tensors =
        safetensors::decode(model).attach_with(|| format!("decode {prefix}{ADAPTER_MODEL}"))?;
    Ok(AdapterWeights {
        rank: config.r,
        alpha: config.lora_alpha,
        target_modules: config.target_modules,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    #[cfg(not(shuttle))]
    use std::sync::Arc;

    use bytes::Bytes;
    use metrl_config::ObjectConfig;

    use super::{Downloads, files};
    use crate::{AdapterWeights, DType, Tensor};

    fn memory_store() -> metrl_object::Store {
        metrl_object::open(&ObjectConfig {
            url: "memory:///".to_owned(),
            endpoint: None,
            public_endpoint: None,
            region: None,
            access_key_id: None,
            secret_access_key: None,
        })
        .expect("in-memory object store opens")
    }

    fn sample_weights() -> AdapterWeights {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "layer.lora_A.weight".to_owned(),
            Tensor::new(Bytes::from_static(&[0; 8]), DType::Float32, vec![2])
                .expect("sample tensor shape matches bytes"),
        );
        AdapterWeights {
            rank: 2,
            alpha: 4.0,
            target_modules: vec!["q_proj".to_owned()],
            tensors,
        }
    }

    #[cfg(not(shuttle))]
    #[tokio::test]
    async fn failed_download_retries_and_finished_download_shares_then_drops() {
        let object = memory_store();
        let downloads = Downloads::default();
        let prefix = "orgs/o/a/";

        let failed = downloads.get(&object, prefix).await;
        assert!(failed.is_err(), "missing adapter prefix must fail");
        assert!(
            downloads.entries.lock().is_empty(),
            "failed download must not remain in entries"
        );

        let weights = sample_weights();
        for file in files(&weights, "mock").expect("adapter files encode") {
            object
                .put(&format!("{prefix}{}", file.name), file.body)
                .await
                .expect("write adapter file");
        }

        let (first, second) = tokio::join!(
            downloads.get(&object, prefix),
            downloads.get(&object, prefix)
        );
        let first = first.expect("first download succeeds after write");
        let second = second.expect("second concurrent download succeeds");
        assert!(
            Arc::ptr_eq(&first.weights, &second.weights),
            "concurrent misses must share one decoded AdapterWeights"
        );
        drop(first);

        let latecomer = downloads
            .get(&object, prefix)
            .await
            .expect("latecomer joins while an earlier caller still holds its handle");
        assert!(
            Arc::ptr_eq(&second.weights, &latecomer.weights),
            "latecomer must reuse weights held by earlier caller"
        );

        drop((second, latecomer));
        assert!(
            downloads.entries.lock().is_empty(),
            "entries must drop once all callers release their preloaded handles"
        );
    }

    // Catches failed singleflight downloads staying cached across retries,
    // Entry::drop removing a replacement entry added by a racing caller, and
    // cancelled callers leaving stale weak entries behind.
    #[cfg(shuttle)]
    #[test]
    fn concurrent_downloads_share_retry_and_clean_up_entries() {
        let prefix = "orgs/o/a/";
        let weights = sample_weights();
        let encoded = files(&weights, "mock").expect("adapter files encode");
        shuttle::check_random(
            move || {
                let encoded = encoded
                    .iter()
                    .map(|file| (file.name, file.body.clone()))
                    .collect::<Vec<_>>();
                shuttle::future::block_on(async move {
                    let object = memory_store();
                    let downloads = Downloads::default();

                    // Phase 1: concurrent callers race against a missing prefix
                    // while one is cancelled mid-flight; every uncancelled
                    // caller fails and the map ends empty.
                    let fail_a = {
                        let downloads = downloads.clone();
                        let object = object.clone();
                        shuttle::future::spawn(async move { downloads.get(&object, prefix).await })
                    };
                    let fail_b = {
                        let downloads = downloads.clone();
                        let object = object.clone();
                        shuttle::future::spawn(async move { downloads.get(&object, prefix).await })
                    };
                    let cancel_abort = fail_b.abort_handle();
                    let aborter = shuttle::future::spawn(async move {
                        cancel_abort.abort();
                    });
                    assert!(
                        fail_a
                            .await
                            .expect("uncancelled missing download completes")
                            .is_err(),
                        "missing adapter prefix must fail"
                    );
                    drop(fail_b.await);
                    aborter.await.expect("aborter completes");
                    assert!(
                        downloads.entries.lock().is_empty(),
                        "failed download left a stale entry in the map"
                    );

                    // Phase 2: write the adapter, then race three callers
                    // (including one that cancels mid-flight) so Entry::drop
                    // and Weak::upgrade interleave across completions.
                    for (name, body) in encoded {
                        object
                            .put(&format!("{prefix}{name}"), body)
                            .await
                            .expect("write adapter file");
                    }
                    let ok_a = {
                        let downloads = downloads.clone();
                        let object = object.clone();
                        shuttle::future::spawn(async move { downloads.get(&object, prefix).await })
                    };
                    let ok_b = {
                        let downloads = downloads.clone();
                        let object = object.clone();
                        shuttle::future::spawn(async move { downloads.get(&object, prefix).await })
                    };
                    let ok_c = {
                        let downloads = downloads.clone();
                        let object = object.clone();
                        shuttle::future::spawn(async move { downloads.get(&object, prefix).await })
                    };
                    let abort_c = ok_c.abort_handle();
                    let aborter_c = shuttle::future::spawn(async move {
                        abort_c.abort();
                    });

                    let first = ok_a
                        .await
                        .expect("first caller completes")
                        .expect("download succeeds once files exist");
                    let second = ok_b
                        .await
                        .expect("second caller completes")
                        .expect("download succeeds once files exist");
                    let third = ok_c.await;
                    aborter_c.await.expect("aborter completes");
                    assert_eq!(first.weights.rank, weights.rank);
                    assert_eq!(second.weights.rank, weights.rank);
                    drop((first, second, third));

                    assert!(
                        downloads.entries.lock().is_empty(),
                        "entries must drop once every caller releases its handle"
                    );
                });
            },
            300,
        );
    }
}
