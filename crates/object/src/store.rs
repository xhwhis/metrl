use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use error_stack::{Report, ResultExt};
use futures_util::{StreamExt, TryStreamExt, stream};
use metrl_config::ObjectConfig;
use metrl_error::ErrorKind;
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::path::Path;
use object_store::prefix::PrefixStore;
use object_store::signer::{Method, Signer};
use object_store::{ObjectStore, ObjectStoreScheme, RetryError};
use url::Url;

use crate::ObjectError;

/// S3 caps a single PUT at 5 GiB, so bodies from this size up upload in parts.
const MULTIPART_THRESHOLD: usize = 64 * 1024 * 1024;
/// Above S3's 5 MiB minimum part size; 10,000 parts of this size cover 640 GiB.
const MULTIPART_CHUNK: usize = 64 * 1024 * 1024;
/// Parts in flight at once, which bounds the memory a body holds in requests.
const MULTIPART_CONCURRENCY: usize = 4;

/// The object store, rooted at the configured URL's path.
#[derive(Clone)]
pub struct Store {
    pub(crate) objects: Arc<dyn ObjectStore>,
    /// Signs URLs that clients read and write objects with themselves;
    /// `None` for a store that cannot, such as a local directory.
    signer: Option<Arc<dyn Signer>>,
    /// The configured URL's path, which every key is under.
    root: Path,
}

pub fn open(config: &ObjectConfig) -> Result<Store, Report<ObjectError>> {
    let url = Url::parse(&config.url)
        .change_context(ObjectError::CONFIG)
        .attach_with(|| format!("url {}", config.url))?;
    let options = [
        ("endpoint", &config.endpoint),
        ("region", &config.region),
        ("access_key_id", &config.access_key_id),
        ("secret_access_key", &config.secret_access_key),
    ];
    let mut options: Vec<(&str, String)> = options
        .into_iter()
        .filter_map(|(key, value)| value.clone().map(|value| (key, value)))
        .collect();
    if config
        .endpoint
        .as_ref()
        .is_some_and(|endpoint| endpoint.starts_with("http://"))
    {
        options.push(("allow_http", "true".to_owned()));
    }
    let (store, root) = object_store::parse_url_opts(&url, options.clone())
        .change_context(ObjectError::CONFIG)
        .attach_with(|| format!("url {}", config.url))?;
    // Empty counts as unset, as an environment variable cannot unset it.
    // The client checks an endpoint only once it signs, so a bad one would
    // fail every signed URL instead of startup. It appends the bucket and key
    // as text, so a query or fragment would swallow them and credentials
    // would show in every URL.
    let public_endpoint = config
        .public_endpoint
        .as_deref()
        .filter(|endpoint| !endpoint.is_empty())
        .map(|endpoint| {
            // `Url::parse` silently strips leading/trailing whitespace and
            // control characters, so reject them before parsing.
            if endpoint.trim() != endpoint || endpoint.chars().any(char::is_control) {
                return Err(Report::new(ObjectError::CONFIG).attach(format!(
                    "public_endpoint {endpoint:?} must not contain leading/trailing whitespace or \
                     control characters"
                )));
            }
            let parsed = Url::parse(endpoint)
                .change_context(ObjectError::CONFIG)
                .attach_with(|| format!("public_endpoint {endpoint}"))?;
            if !matches!(parsed.scheme(), "http" | "https")
                || !parsed.has_host()
                || parsed.query().is_some()
                || parsed.fragment().is_some()
                || !parsed.username().is_empty()
                || parsed.password().is_some()
            {
                return Err(Report::new(ObjectError::CONFIG).attach(
                    "public_endpoint must be an http or https URL without a query, fragment, or \
                     credentials",
                ));
            }
            // Virtual-hosted S3 keeps `S3Endpoint` verbatim and appends
            // `/<key>`, so strip trailing slashes from the normalized URL.
            Ok(parsed.as_str().trim_end_matches('/').to_owned())
        })
        .transpose()?;
    let s3 = matches!(
        ObjectStoreScheme::parse(&url),
        Ok((ObjectStoreScheme::AmazonS3, _))
    );
    let signer: Option<Arc<dyn Signer>> = match (s3, public_endpoint) {
        (true, public_endpoint) => {
            let builder = options.into_iter().try_fold(
                AmazonS3Builder::new().with_url(config.url.clone()),
                |builder, (key, value)| {
                    key.parse()
                        .map(|key| builder.with_config(key, value))
                        .change_context(ObjectError::CONFIG)
                },
            )?;
            // Signing sends no request, so this client needs only the
            // endpoint that clients reach. Set as the S3 endpoint, which the
            // client prefers to `endpoint` and which a URL naming the store,
            // such as an R2 one, does not override.
            let builder = match public_endpoint {
                Some(endpoint) => builder.with_config(AmazonS3ConfigKey::S3Endpoint, endpoint),
                None => builder,
            };
            Some(Arc::new(
                builder.build().change_context(ObjectError::CONFIG)?,
            ))
        }
        (false, Some(_)) => {
            return Err(Report::new(ObjectError::CONFIG)
                .attach("public_endpoint needs an S3 store, the only kind that signs URLs"));
        }
        (false, None) => None,
    };
    Ok(Store {
        objects: Arc::new(PrefixStore::new(store, root.clone())),
        signer,
        root,
    })
}

impl Store {
    pub async fn put(&self, key: &str, bytes: Bytes) -> Result<(), Report<ObjectError>> {
        put_bytes(
            self.objects.as_ref(),
            key,
            bytes,
            MULTIPART_THRESHOLD,
            MULTIPART_CHUNK,
        )
        .await
        .map_err(report)
        .attach_with(|| format!("put {key}"))
    }

    pub async fn get(&self, key: &str) -> Result<Bytes, Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        let attach = || format!("get {key}");
        self.objects
            .get(&Path::from(key))
            .await
            .map_err(report)
            .attach_with(attach)?
            .bytes()
            .await
            .map_err(report)
            .attach_with(attach)
    }

    /// Reads `key`, returning `Ok(None)` when the object does not exist.
    pub async fn get_optional(&self, key: &str) -> Result<Option<Bytes>, Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        let attach = || format!("get {key}");
        let result = match self.objects.get(&Path::from(key)).await {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(report(error)).attach_with(attach),
        };
        result
            .bytes()
            .await
            .map(Some)
            .map_err(report)
            .attach_with(attach)
    }

    pub async fn get_range(
        &self, key: &str, range: Range<u64>,
    ) -> Result<Bytes, Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        self.objects
            .get_range(&Path::from(key), range.clone())
            .await
            .map_err(report)
            .attach_with(|| format!("get {key} bytes {range:?}"))
    }

    /// The object's size, or `None` when it does not exist.
    pub async fn size(&self, key: &str) -> Result<Option<u64>, Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        match self.objects.head(&Path::from(key)).await {
            Ok(meta) => Ok(Some(meta.size)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(report(error)).attach_with(|| format!("head {key}")),
        }
    }

    pub async fn delete(&self, key: &str) -> Result<(), Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        self.objects
            .delete(&Path::from(key))
            .await
            .map_err(report)
            .attach_with(|| format!("delete {key}"))
    }

    pub async fn copy(&self, from: &str, to: &str) -> Result<(), Report<ObjectError>> {
        use object_store::ObjectStoreExt;
        self.objects
            .copy(&Path::from(from), &Path::from(to))
            .await
            .map_err(report)
            .attach_with(|| format!("copy {from} to {to}"))
    }

    /// Whether [`Self::signed_url`] can sign: only S3 stores do.
    pub fn signs(&self) -> bool {
        self.signer.is_some()
    }

    /// A URL that lets whoever holds it `method` the object at `key` for
    /// `expires_in`, without credentials.
    pub async fn signed_url(
        &self, method: Method, key: &str, expires_in: Duration,
    ) -> Result<Url, Report<ObjectError>> {
        let signer = self.signer.as_ref().ok_or_else(|| {
            Report::new(ObjectError::new(
                ErrorKind::Internal,
                "the object store cannot sign URLs; use an S3 store",
            ))
        })?;
        let path = self.root.parts().chain(Path::from(key).parts()).collect();
        signer
            .signed_url(method.clone(), &path, expires_in)
            .await
            .map_err(report)
            .attach_with(|| format!("sign {method} {key}"))
    }
}

/// Uploads `bytes` with one PUT below `threshold`, and otherwise as a multipart
/// upload of `chunk_size` parts. The sizes are parameters so tests can split
/// small bodies.
async fn put_bytes(
    objects: &dyn ObjectStore, key: &str, bytes: Bytes, threshold: usize, chunk_size: usize,
) -> object_store::Result<()> {
    use object_store::ObjectStoreExt;
    let path = Path::from(key);
    if bytes.len() < threshold {
        return objects.put(&path, bytes.into()).await.map(|_| ());
    }
    let mut upload = objects.put_multipart(&path).await?;
    // A part's number follows the order its `put_part` is called in, so the
    // stream calls them in order and only the part uploads overlap.
    let uploaded = stream::iter((0..bytes.len()).step_by(chunk_size))
        .map(|start| {
            let end = bytes.len().min(start + chunk_size);
            upload.put_part(bytes.slice(start..end).into())
        })
        .buffered(MULTIPART_CONCURRENCY)
        .try_collect::<Vec<()>>()
        .await;
    let finished = match uploaded {
        Ok(_) => upload.complete().await.map(|_| ()),
        Err(error) => Err(error),
    };
    if finished.is_err() {
        // Best effort: a failed abort leaves parts for the store to expire.
        upload.abort().await.ok();
    }
    finished
}

pub(crate) fn report(error: object_store::Error) -> Report<ObjectError> {
    let context = match error {
        object_store::Error::NotFound { .. }
        | object_store::Error::InvalidPath { .. }
        | object_store::Error::NotImplemented { .. }
        | object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => ObjectError::REJECTED,
        _ if rejected_by_store(&error) => ObjectError::REJECTED,
        _ => ObjectError::REQUEST,
    };
    Report::new(error).change_context(context)
}

/// Whether the store answered with a client error that repeating the request
/// cannot fix, such as `EntityTooLarge`. A request that got no response, such
/// as a dropped connection, has no status and stays retryable.
fn rejected_by_store(error: &object_store::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(retry) = current.downcast_ref::<RetryError>() {
            return retry
                .status()
                .is_some_and(|status| is_permanent_rejection(status.as_u16(), retry.body()));
        }
        source = current.source();
    }
    false
}

/// A 4xx that repeats identically. 408 and 429 ask the client to try again
/// later, so they stay retryable. S3 answers a stalled upload with
/// `400 RequestTimeout`, which a new attempt can clear.
fn is_permanent_rejection(status: u16, body: Option<&str>) -> bool {
    let stalled_upload =
        status == 400 && body.is_some_and(|body| body.contains("<Code>RequestTimeout</Code>"));
    (400..500).contains(&status) && !matches!(status, 408 | 429) && !stalled_upload
}

#[cfg(test)]
mod tests {
    use futures_util::FutureExt;

    use super::*;

    fn s3_config(public_endpoint: &str) -> ObjectConfig {
        ObjectConfig {
            url: "https://bucket.s3.us-east-1.amazonaws.com".to_owned(),
            endpoint: None,
            public_endpoint: Some(public_endpoint.to_owned()),
            region: Some("us-east-1".to_owned()),
            access_key_id: Some("test".to_owned()),
            secret_access_key: Some("test".to_owned()),
        }
    }

    // Catches `public_endpoint` passing unnormalized strings or trailing
    // slashes to virtual-hosted S3 signers, which otherwise fail at sign time
    // or emit double-slash URLs.
    #[test]
    fn public_endpoint_rejects_whitespace_and_trims_trailing_slash() {
        assert!(
            open(&s3_config("https://objects.example.com ")).is_err(),
            "trailing whitespace in public_endpoint must fail startup"
        );
        assert!(
            open(&s3_config("https://objects.example.com\n")).is_err(),
            "control characters in public_endpoint must fail startup"
        );
        let store = open(&s3_config("https://objects.example.com/"))
            .expect("valid virtual-hosted public_endpoint opens");
        let signed = store
            .signed_url(
                Method::GET,
                "orgs/alpha/adapter_model.safetensors",
                Duration::from_secs(60),
            )
            .now_or_never()
            .expect("signing resolves synchronously without I/O")
            .expect("normalized public_endpoint signs cleanly");
        assert_eq!(
            signed.path(),
            "/orgs/alpha/adapter_model.safetensors",
            "virtual-hosted signed URL must not contain a double slash"
        );
    }

    // Three full 4 KiB parts and a 123-byte tail, so the last part is short and
    // the body is not a multiple of the part size.
    #[tokio::test]
    async fn multipart_put_round_trips_bytes_across_parts() {
        use object_store::ObjectStoreExt;
        let dir =
            std::env::temp_dir().join(format!("metrl-object-multipart-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the test directory");
        let objects =
            object_store::local::LocalFileSystem::new_with_prefix(&dir).expect("local store opens");
        let body = Bytes::from(
            (0..4096 * 3 + 123)
                .map(|index| u8::try_from(index % 251).expect("a remainder fits in a byte"))
                .collect::<Vec<u8>>(),
        );
        let key = "orgs/alpha/weights.safetensors";
        // A threshold of 0 sends the body down the multipart path.
        let put = put_bytes(&objects, key, body.clone(), 0, 4096).await;
        let stored = objects
            .get(&Path::from(key))
            .await
            .expect("the object exists")
            .bytes()
            .await
            .expect("the object reads");
        std::fs::remove_dir_all(&dir).expect("remove the test directory");
        put.expect("multipart put succeeds");
        assert_eq!(
            stored, body,
            "parts must reassemble in order, byte for byte"
        );
    }

    /// Repeating these requests fails the same way, so retrying wastes time.
    /// Retrying 408, 429, or 5xx can succeed, so those stay retryable, and so
    /// does S3's `400 RequestTimeout`, which only a 400 with that body exempts.
    #[test]
    fn only_client_errors_that_repeat_identically_are_permanent() {
        let entity_too_large = Some("<Error><Code>EntityTooLarge</Code></Error>");
        let request_timeout = Some("<Error><Code>RequestTimeout</Code></Error>");
        for status in [400, 403, 404, 412, 413] {
            assert!(
                is_permanent_rejection(status, None),
                "{status} repeats identically, so retrying cannot help"
            );
        }
        assert!(
            is_permanent_rejection(400, entity_too_large),
            "EntityTooLarge repeats identically, so it is permanent"
        );
        assert!(
            is_permanent_rejection(403, request_timeout),
            "only a 400 with a RequestTimeout body is exempt"
        );
        for status in [408, 429, 500, 503] {
            assert!(
                !is_permanent_rejection(status, None),
                "{status} may succeed on a later attempt"
            );
        }
        assert!(
            !is_permanent_rejection(400, request_timeout),
            "a stalled upload's 400 RequestTimeout may succeed on a later attempt"
        );
    }

    #[test]
    fn report_classifies_missing_and_unanswered_requests() {
        let missing = object_store::Error::NotFound {
            path: "orgs/alpha/weights.safetensors".to_owned(),
            source: "not found".into(),
        };
        assert!(
            matches!(report(missing).current_context().kind, ErrorKind::Internal),
            "a missing object needs an operator, so it is not retried"
        );
        let dropped = object_store::Error::Generic {
            store: "S3",
            source: "connection reset".into(),
        };
        assert!(
            matches!(
                report(dropped).current_context().kind,
                ErrorKind::Unavailable
            ),
            "a request that got no response may succeed on retry"
        );
    }
}
