//! Postgres integration tests for `metrl-meta`: real Postgres 18 schema,
//! binary `pgoutput` logical replication (including out-of-line TOAST `u`
//! columns), lease takeover, and generation fencing.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use metrl_meta::{Append, Created, NewTask, Store, TaskRecord, View};
use metrl_types::{
    Base, Generation, KeyHash, LoraModule, Model, ModelId, OrgId, Outcome, RequestId, Role, Seq,
    ServerId, SessionId, TaskInput, WorkerId,
};
use uuid::Uuid;

fn base_url() -> String {
    std::env::var("METRL_TEST_POSTGRES")
        .unwrap_or_else(|_| "postgres://metrl@127.0.0.1:5432".to_owned())
}

fn sql_path(script: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/sql")
        .join(format!("{script}.sql"))
}

fn run_psql(script: &str, database: &str, name: &str) {
    let sql = std::fs::read(sql_path(script)).expect("test SQL script must be readable");
    let mut child = Command::new("psql")
        .arg(format!("{}/{database}", base_url()))
        .args([
            "-X",
            "-q",
            "-At",
            "-v",
            "ON_ERROR_STOP=1",
            &format!("--set=name={name}"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("psql must be installed to run Postgres integration tests");
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .expect("stdin is piped")
            .write_all(&sql)
            .expect("write SQL script to psql stdin");
    }
    let output = child.wait_with_output().expect("wait for psql");
    assert!(
        output.status.success(),
        "psql {script} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// An isolated Postgres database created via `tests/sql/create_database.sql`
/// and dropped via `tests/sql/drop_database.sql` when the guard leaves scope.
struct TempDb {
    name: String,
}

impl TempDb {
    fn create() -> Self {
        let name = format!("metrl_meta_{}", Uuid::now_v7().simple());
        run_psql("create_database", "postgres", &name);
        Self { name }
    }

    fn url(&self) -> String {
        format!("{}/{}", base_url(), self.name)
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        run_psql("drop_database", "postgres", &self.name);
    }
}

/// Builds a `Base` whose `bases` JSONB payload exceeds Postgres's TOAST
/// threshold even after compression, so an `extend_worker` renewal that leaves
/// `bases` untouched emits a real `pgoutput` `u` (TOAST unchanged) column.
fn toasted_base() -> Base {
    let mut lora_modules = BTreeMap::new();
    // Pseudo-random hex tokens defeat Postgres pglz/lz4 inline compression so
    // the JSONB row is stored out-of-line in pg_toast.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for index in 0..400_u32 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let a = state;
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let b = state;
        lora_modules.insert(
            format!("model.layers.{index:03}.k_{a:016x}_{b:016x}.q_proj"),
            LoraModule {
                input_dims: 1024 + index,
                output_dims: 2048 + index,
            },
        );
    }
    Base {
        name: "toasted-mock".to_owned(),
        revision: "rev-toast-1".to_owned(),
        arch: "qwen3".to_owned(),
        tokenizer_id: "Qwen/Qwen3-0.6B".to_owned(),
        max_context_length: 4096,
        max_lora_rank: 32,
        roles: vec![Role::Trainer, Role::Sampler],
        lora_modules: Arc::new(lora_modules),
    }
}

async fn wait_view(view: &mut View, check: impl Fn(&View) -> bool, message: &str) {
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        while !check(view) {
            view.changed().await;
        }
    })
    .await;
    assert!(result.is_ok(), "{message}");
}

// Catches real Postgres 18 wire-format regressions in binary pgoutput decoding
// (including out-of-line TOAST unchanged columns on worker renewal), lease
// takeover fencing in SQL, and CDC delivery of task inserts and completions.
#[test]
fn cdc_preserves_real_postgres_toasted_bases_and_fences_stale_owner() {
    // Dropped after the Tokio runtime shuts down so all pooled connections and
    // temporary replication slots close before `DROP DATABASE`.
    let db = TempDb::create();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    runtime.block_on(async {
        let store = metrl_meta::connect(&db.url()).expect("connect to temp database");
        store.migrate().await.expect("apply schema");

        let server_a = ServerId(Uuid::now_v7());
        assert!(
            store
                .insert_server(server_a, 1, "127.0.0.1:7581", Duration::from_secs(30))
                .await
                .expect("insert server_a"),
            "server_a tag 1 must register"
        );

        let mut cdc = metrl_meta::follow(store.clone(), server_a);
        cdc.ready().await;
        let mut view = cdc.view();

        let org = OrgId("alpha".to_owned());
        verify_toasted_worker_renewal(&store, &mut view, &org).await;
        verify_takeover_fencing_and_task_cdc(&store, &mut view, server_a, &org).await;
    });

    drop(runtime);
    drop(db);
}

async fn verify_toasted_worker_renewal(store: &Store, view: &mut View, org: &OrgId) {
    let worker_id = WorkerId(Uuid::now_v7());
    let base = toasted_base();
    let conflicts = store
        .register_worker(
            worker_id,
            "127.0.0.1:7590",
            std::slice::from_ref(&base),
            Duration::from_secs(30),
        )
        .await
        .expect("first register_worker");
    assert!(conflicts.is_empty(), "first worker has no base conflicts");
    wait_view(
        view,
        |v| v.workers().iter().any(|w| w.id == worker_id),
        "initial worker insert never reached CDC view",
    )
    .await;

    // Second registration with identical addr and bases runs
    // `extend_worker.sql`, updating only `alive_until` so Postgres sends
    // `bases` as a binary pgoutput `u` (TOAST unchanged) column.
    let conflicts = store
        .register_worker(
            worker_id,
            "127.0.0.1:7590",
            std::slice::from_ref(&base),
            Duration::from_secs(60),
        )
        .await
        .expect("second register_worker (TOAST renewal)");
    assert!(conflicts.is_empty(), "renewal has no base conflicts");

    // Commit a later write and wait for it in CDC, proving the preceding
    // TOAST-unchanged `UPDATE workers` commit was decoded and applied.
    let marker = KeyHash::of("tml-meta-pg-test-key");
    store
        .create_api_key(org, marker)
        .await
        .expect("create marker api key");
    wait_view(
        view,
        |v| v.org(&marker).as_ref() == Some(org),
        "marker key commit after TOAST renewal never reached CDC view",
    )
    .await;

    let workers = view.workers();
    let kept = workers
        .iter()
        .find(|w| w.id == worker_id)
        .expect("worker must remain live after TOAST renewal");
    assert_eq!(
        kept.bases,
        vec![base],
        "TOAST-unchanged renewal must preserve every field of workers.bases"
    );
    assert!(
        view.ensure_fresh().is_ok(),
        "view must remain fresh after TOAST-unchanged renewal"
    );
}

async fn verify_takeover_fencing_and_task_cdc(
    store: &Store, view: &mut View, first_server: ServerId, org: &OrgId,
) {
    let (model_id, first_lease) =
        create_model_and_insert_task(store, view, first_server, org).await;
    let second_lease = hand_over_lease(store, first_server, model_id).await;

    let outcome = Outcome::ForwardBackward {
        output_key: "orgs/alpha/out.pb".to_owned(),
    };
    let stale = store
        .complete_task(&first_lease, Seq(1), &outcome)
        .await
        .expect("stale complete_task query");
    assert_eq!(
        (stale.owned, stale.recorded),
        (false, false),
        "generation 1 owner must be fenced once generation 2 owns the model"
    );
    assert_eq!(
        store.applied(org, model_id).await.expect("read applied"),
        Some(Seq(0)),
        "fenced write must not advance applied"
    );

    let fresh: TaskRecord = store
        .complete_task(&second_lease, Seq(1), &outcome)
        .await
        .expect("current owner complete_task");
    assert_eq!(
        (fresh.owned, fresh.recorded),
        (true, true),
        "generation 2 owner must record seq 1"
    );
    assert_eq!(
        store.applied(org, model_id).await.expect("read applied"),
        Some(Seq(1)),
        "recorded outcome must advance applied to 1"
    );
    wait_view(
        view,
        |v| {
            v.task(model_id, Seq(1))
                .is_some_and(|t| t.outcome.as_ref() == Some(&outcome))
        },
        "completed task outcome never reached CDC view",
    )
    .await;
}

async fn create_model_and_insert_task(
    store: &Store, view: &mut View, first_server: ServerId, org: &OrgId,
) -> (ModelId, metrl_meta::Lease) {
    let session = SessionId(Uuid::now_v7());
    assert!(
        store
            .create_session(session, org, Duration::from_secs(60), 4)
            .await
            .expect("create session"),
        "session must be created within org quota"
    );
    let model_id = ModelId { session, index: 0 };
    let created = store
        .create_model(&Model {
            id: model_id,
            org: org.clone(),
            request: RequestId(Uuid::now_v7()),
            base: "toasted-mock".to_owned(),
            base_revision: "rev-toast-1".to_owned(),
            arch: "qwen3".to_owned(),
            tokenizer_id: "Qwen/Qwen3-0.6B".to_owned(),
            lora_rank: 4,
            seed: 5,
            source: None,
        })
        .await
        .expect("create model");
    assert!(
        matches!(created, Created::Model(_)),
        "fresh model must be created"
    );

    let owned = store
        .renew_leases(first_server, Duration::from_secs(30), false)
        .await
        .expect("first server acquires lease");
    assert_eq!(owned.len(), 1, "first server must own the only model");
    let first_lease = owned.into_iter().next().expect("first lease present");
    assert_eq!(
        first_lease.generation,
        Generation(1),
        "initial lease starts at generation 1"
    );

    let appended = store
        .insert_task(&NewTask {
            model: model_id,
            seq: Seq(1),
            request: RequestId(Uuid::now_v7()),
            org,
            input: &TaskInput::ForwardBackward,
            trace_ctx: None,
        })
        .await
        .expect("insert task");
    assert_eq!(appended, Append::Appended, "seq 1 must append");
    wait_view(
        view,
        |v| {
            v.task(model_id, Seq(1))
                .is_some_and(|t| t.outcome.is_none())
        },
        "inserted task seq 1 never reached CDC view",
    )
    .await;
    (model_id, first_lease)
}

async fn hand_over_lease(
    store: &Store, first_server: ServerId, model_id: ModelId,
) -> metrl_meta::Lease {
    let second_server = ServerId(Uuid::now_v7());
    assert!(
        store
            .insert_server(second_server, 2, "127.0.0.1:7582", Duration::from_secs(30))
            .await
            .expect("insert second server"),
        "second server tag 2 must register"
    );
    store
        .release_leases(first_server)
        .await
        .expect("release first server leases");
    store
        .delete_server(first_server)
        .await
        .expect("delete first server");
    let taken = store
        .renew_leases(second_server, Duration::from_secs(30), false)
        .await
        .expect("second server takes over lease");
    let second_lease = taken
        .into_iter()
        .find(|l| l.model == model_id)
        .expect("second server must take over the released model");
    assert_eq!(
        second_lease.generation,
        Generation(2),
        "takeover must advance generation to 2"
    );
    second_lease
}
