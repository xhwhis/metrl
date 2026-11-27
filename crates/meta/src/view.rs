use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::time::{Duration, Instant, SystemTime};

use error_stack::Report;
use metrl_types::{
    Base, CheckpointKind, KeyHash, ModelId, OrgId, Outcome, RequestId, Seq, ServerId, TaskInput,
    WorkerId,
};
use tokio::sync::watch;
use tokio_postgres::types::{FromSql, Json, Type};

use crate::pgoutput::{Relation, Value};
use crate::{MetaError, Quotas};

#[derive(Clone, Debug)]
pub struct Worker {
    pub id: WorkerId,
    pub addr: String,
    pub bases: Vec<Base>,
}

/// A running server, as it recorded itself.
#[derive(Clone, Debug)]
pub struct Server {
    pub id: ServerId,
    /// What its sample request ids carry.
    tag: u32,
    /// Where other servers reach its peer service.
    pub peer_addr: String,
    /// By the database's clock; past it, the server is gone.
    pub alive_until: SystemTime,
}

/// A task in its model's log.
#[derive(Clone, Debug)]
pub struct Task {
    pub model: ModelId,
    pub seq: Seq,
    pub request: RequestId,
    pub org: OrgId,
    pub input: TaskInput,
    /// `None` while the task is pending.
    pub outcome: Option<Outcome>,
    /// When the receiving server appended it, by that server's clock.
    pub created_at: SystemTime,
    /// When its outcome was recorded, by the database's clock; `None` while
    /// the task is pending.
    pub completed_at: Option<SystemTime>,
    /// The W3C `traceparent` of the request that submitted it, so its owner
    /// continues that trace; `None` when traces are not exported.
    pub trace_ctx: Option<String>,
}

/// Saved weights: an adapter a sampler loads, or a trainer's state.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    /// The request of the save that wrote it.
    pub id: RequestId,
    org: OrgId,
    pub model: ModelId,
    /// The seq of the save that wrote it.
    pub seq: Seq,
    pub kind: CheckpointKind,
    /// `None` for an unnamed save.
    pub name: Option<String>,
    /// An unnamed sampler save that the model's later inflight saves
    /// supersede for its sampling session.
    pub inflight: bool,
    /// Object prefix of the checkpoint's files, ending in `/`.
    pub prefix: String,
    pub base: String,
    pub base_revision: String,
    pub lora_rank: u32,
    /// By the database's clock; `None` never expires.
    expires_at: Option<SystemTime>,
}

impl Checkpoint {
    /// An expired checkpoint reads as deleted before a sweep deletes it.
    fn live(&self) -> bool {
        self.expires_at
            .is_none_or(|expires_at| expires_at > SystemTime::now())
    }
}

/// How far behind the database the view may be before readers must stop
/// trusting it.
const STALE_AFTER: Duration = Duration::from_secs(30);

#[derive(Clone, Copy)]
struct TaskKey {
    model: ModelId,
    seq: Seq,
}

/// A named checkpoint as a `tinker://` path names it.
#[derive(Eq, Hash, PartialEq)]
struct CheckpointName {
    model: ModelId,
    kind: CheckpointKind,
    name: String,
}

/// The replicated control state, as of the last applied transaction.
#[derive(Default)]
pub(crate) struct State {
    orgs: HashMap<OrgId, Quotas>,
    keys: HashMap<KeyHash, OrgId>,
    workers: HashMap<WorkerId, Worker>,
    servers: HashMap<ServerId, Server>,
    tasks: HashMap<ModelId, BTreeMap<Seq, Task>>,
    requests: HashMap<RequestId, TaskKey>,
    /// How many of each model's tasks have no outcome, so admission does not
    /// scan the whole log.
    pending: HashMap<ModelId, usize>,
    checkpoints: HashMap<RequestId, Checkpoint>,
    checkpoint_names: HashMap<CheckpointName, RequestId>,
    /// Each model's inflight saves by seq, so a sample finds the newest
    /// without scanning every checkpoint.
    inflight: HashMap<ModelId, BTreeMap<Seq, RequestId>>,
    /// Every commit made before this instant has been applied; set by scans
    /// and heartbeats.
    pub(crate) fresh_at: Option<Instant>,
}

/// One row change, decoded from a scan or the change stream.
pub(crate) enum Change {
    PutOrg { id: OrgId, quotas: Quotas },
    DeleteOrg { id: OrgId },
    PutKey { hash: KeyHash, org: OrgId },
    DeleteKey { hash: KeyHash },
    PutWorker(Worker),
    DeleteWorker { id: WorkerId },
    PutServer(Server),
    DeleteServer { id: ServerId },
    PutTask(Task),
    DeleteTask { model: ModelId, seq: Seq },
    PutCheckpoint(Checkpoint),
    DeleteCheckpoint { id: RequestId },
    ClearOrgs,
    ClearKeys,
    ClearWorkers,
    ClearServers,
    ClearTasks,
    ClearCheckpoints,
}

impl State {
    pub(crate) fn apply(&mut self, change: Change) {
        match change {
            Change::PutOrg { id, quotas } => {
                self.orgs.insert(id, quotas);
            }
            Change::DeleteOrg { id } => {
                self.orgs.remove(&id);
            }
            Change::PutKey { hash, org } => {
                self.keys.insert(hash, org);
            }
            Change::DeleteKey { hash } => {
                self.keys.remove(&hash);
            }
            Change::PutWorker(worker) => {
                self.workers.insert(worker.id, worker);
            }
            Change::DeleteWorker { id } => {
                self.workers.remove(&id);
            }
            Change::PutServer(server) => {
                self.servers.insert(server.id, server);
            }
            Change::DeleteServer { id } => {
                self.servers.remove(&id);
            }
            Change::PutTask(task) => {
                let model = task.model;
                let key = TaskKey {
                    model,
                    seq: task.seq,
                };
                let request = task.request;
                let pending = task.outcome.is_none();
                let replaced = self.tasks.entry(model).or_default().insert(task.seq, task);
                if let Some(replaced) = &replaced {
                    self.requests.remove(&replaced.request);
                }
                self.requests.insert(request, key);
                let count = self.pending.entry(model).or_default();
                // A replaced pending task was counted, so this cannot
                // underflow.
                *count = *count + usize::from(pending)
                    - usize::from(replaced.is_some_and(|task| task.outcome.is_none()));
            }
            Change::DeleteTask { model, seq } => {
                if let Some(task) = self.tasks.get_mut(&model).and_then(|log| log.remove(&seq)) {
                    self.requests.remove(&task.request);
                    if task.outcome.is_none() {
                        *self
                            .pending
                            .get_mut(&model)
                            .expect("a pending task in the log was counted") -= 1;
                    }
                }
            }
            Change::PutCheckpoint(checkpoint) => {
                // A replaced row may have held another name.
                self.remove_checkpoint(checkpoint.id);
                if let Some(name) = &checkpoint.name {
                    let key = CheckpointName {
                        model: checkpoint.model,
                        kind: checkpoint.kind,
                        name: name.clone(),
                    };
                    self.checkpoint_names.insert(key, checkpoint.id);
                }
                if checkpoint.inflight {
                    self.inflight
                        .entry(checkpoint.model)
                        .or_default()
                        .insert(checkpoint.seq, checkpoint.id);
                }
                self.checkpoints.insert(checkpoint.id, checkpoint);
            }
            Change::DeleteCheckpoint { id } => self.remove_checkpoint(id),
            Change::ClearOrgs => self.orgs.clear(),
            Change::ClearKeys => self.keys.clear(),
            Change::ClearWorkers => self.workers.clear(),
            Change::ClearServers => self.servers.clear(),
            Change::ClearTasks => {
                self.tasks.clear();
                self.requests.clear();
                self.pending.clear();
            }
            Change::ClearCheckpoints => {
                self.checkpoints.clear();
                self.checkpoint_names.clear();
                self.inflight.clear();
            }
        }
    }

    fn remove_checkpoint(&mut self, id: RequestId) {
        let Some(checkpoint) = self.checkpoints.remove(&id) else {
            return;
        };
        if let Some(name) = checkpoint.name {
            self.checkpoint_names.remove(&CheckpointName {
                model: checkpoint.model,
                kind: checkpoint.kind,
                name,
            });
        }
        if checkpoint.inflight
            && let Some(saves) = self.inflight.get_mut(&checkpoint.model)
        {
            saves.remove(&checkpoint.seq);
            if saves.is_empty() {
                self.inflight.remove(&checkpoint.model);
            }
        }
    }
}

/// How far behind the database the view may be.
pub struct Lag {
    pub behind: Duration,
    /// Past the point readers stop trusting the view, as [`View::ensure_fresh`]
    /// judges it.
    pub stale: bool,
}

/// Read access to the replicated control state.
#[derive(Clone)]
pub struct View(pub(crate) watch::Receiver<State>);

impl View {
    /// A view of an empty control plane that never changes.
    pub fn empty() -> Self {
        Self(watch::channel(State::default()).1)
    }

    /// Fails once the view may be more than [`STALE_AFTER`] behind the
    /// database, because revoked keys and removed workers may still appear.
    pub fn ensure_fresh(&self) -> Result<(), Report<MetaError>> {
        let fresh_at = self.0.borrow().fresh_at;
        match fresh_at.map(|at| at.elapsed()) {
            Some(elapsed) if elapsed <= STALE_AFTER => Ok(()),
            Some(elapsed) => {
                Err(Report::new(MetaError::Unavailable).attach(format!(
                    "control state last confirmed {}s ago",
                    elapsed.as_secs()
                )))
            }
            None => Err(Report::new(MetaError::Unavailable).attach("control state never loaded")),
        }
    }

    /// Whether every commit made before `at` has been applied.
    pub fn applied_through(&self, at: Instant) -> bool {
        self.0
            .borrow()
            .fresh_at
            .is_some_and(|fresh_at| fresh_at >= at)
    }

    /// How far behind the database the view may be. `None` before the first
    /// scan.
    pub fn lag(&self) -> Option<Lag> {
        self.0.borrow().fresh_at.map(|at| {
            let behind = at.elapsed();
            Lag {
                behind,
                stale: behind > STALE_AFTER,
            }
        })
    }

    pub fn org(&self, key: &KeyHash) -> Option<OrgId> {
        self.0.borrow().keys.get(key).cloned()
    }

    /// The org's quotas; the schema's defaults until its row reaches the view.
    pub fn quotas(&self, org: &OrgId) -> Quotas {
        self.0.borrow().orgs.get(org).copied().unwrap_or_default()
    }

    /// How many servers' rows say they are alive.
    pub fn live_servers(&self) -> usize {
        let now = SystemTime::now();
        self.0
            .borrow()
            .servers
            .values()
            .filter(|server| server.alive_until > now)
            .count()
    }

    pub fn workers(&self) -> Vec<Worker> {
        self.0.borrow().workers.values().cloned().collect()
    }

    pub fn servers(&self) -> Vec<Server> {
        self.0.borrow().servers.values().cloned().collect()
    }

    /// The server whose sample request ids carry `tag`, if one recorded it.
    pub fn server_by_tag(&self, tag: u32) -> Option<Server> {
        self.0
            .borrow()
            .servers
            .values()
            .find(|server| server.tag == tag)
            .cloned()
    }

    /// The model's tasks after `seq`, in seq order.
    pub fn tasks_after(&self, model: ModelId, seq: Seq) -> Vec<Task> {
        self.0
            .borrow()
            .tasks
            .get(&model)
            .map_or_else(Vec::new, |log| {
                log.range((Bound::Excluded(seq), Bound::Unbounded))
                    .map(|(_, task)| task.clone())
                    .collect()
            })
    }

    pub fn task(&self, model: ModelId, seq: Seq) -> Option<Task> {
        self.0.borrow().tasks.get(&model)?.get(&seq).cloned()
    }

    pub fn task_by_request(&self, request: RequestId) -> Option<Task> {
        let state = self.0.borrow();
        let key = state.requests.get(&request)?;
        state.tasks.get(&key.model)?.get(&key.seq).cloned()
    }

    /// How many of the model's tasks have no outcome yet.
    pub fn pending_tasks(&self, model: ModelId) -> usize {
        self.0.borrow().pending.get(&model).copied().unwrap_or(0)
    }

    pub fn checkpoint(&self, org: &OrgId, id: RequestId) -> Option<Checkpoint> {
        self.0
            .borrow()
            .checkpoints
            .get(&id)
            .filter(|checkpoint| checkpoint.org == *org && checkpoint.live())
            .cloned()
    }

    pub fn named_checkpoint(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
    ) -> Option<Checkpoint> {
        let state = self.0.borrow();
        let key = CheckpointName {
            model,
            kind,
            name: name.to_owned(),
        };
        state
            .checkpoints
            .get(state.checkpoint_names.get(&key)?)
            .filter(|checkpoint| checkpoint.org == *org && checkpoint.live())
            .cloned()
    }

    /// The model's newest live inflight save.
    pub fn newest_inflight(&self, org: &OrgId, model: ModelId) -> Option<Checkpoint> {
        let state = self.0.borrow();
        state
            .inflight
            .get(&model)?
            .values()
            .rev()
            .filter_map(|id| state.checkpoints.get(id))
            .find(|checkpoint| checkpoint.org == *org && checkpoint.live())
            .cloned()
    }

    /// Resolves once the view has changed since this handle last waited.
    pub async fn changed(&mut self) {
        // The sender lives as long as the follower task, which never returns;
        // a view that can no longer change never resolves.
        if self.0.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

/// A row from either a query or the change stream.
pub(crate) trait Columns {
    fn get<'a, T: FromSql<'a>>(&'a self, name: &str) -> Result<T, Report<MetaError>>;
}

impl Columns for tokio_postgres::Row {
    fn get<'a, T: FromSql<'a>>(&'a self, name: &str) -> Result<T, Report<MetaError>> {
        use error_stack::ResultExt;
        self.try_get(name)
            .change_context(MetaError::Query)
            .attach_with(|| format!("column {name}"))
    }
}

pub(crate) struct ChangedRow<'r> {
    pub(crate) relation: &'r Relation,
    pub(crate) values: &'r [Value],
}

impl Columns for ChangedRow<'_> {
    fn get<'a, T: FromSql<'a>>(&'a self, name: &str) -> Result<T, Report<MetaError>> {
        let error =
            || Report::new(MetaError::Cdc).attach(format!("{}.{name}", self.relation.table));
        let index = self
            .relation
            .columns
            .iter()
            .position(|column| column.name == name)
            .ok_or_else(error)?;
        let oid = self.relation.columns[index].type_oid;
        let ty = Type::from_oid(oid)
            .filter(T::accepts)
            .ok_or_else(|| error().attach(format!("unexpected type oid {oid}")))?;
        match self.values.get(index) {
            Some(Value::Binary(bytes)) => T::from_sql(&ty, bytes),
            Some(Value::Null) => T::from_sql_null(&ty),
            // An omitted TOAST value cannot be applied; the stream resyncs.
            Some(Value::Unchanged) | None => return Err(error().attach("value not sent")),
        }
        .map_err(|cause| error().attach(cause.to_string()))
    }
}

/// Model ids are stored as their text form.
pub(crate) fn model_id(row: &impl Columns, column: &str) -> Result<ModelId, Report<MetaError>> {
    use error_stack::ResultExt;
    row.get::<&str>(column)?
        .parse()
        .change_context(MetaError::Query)
        .attach_with(|| format!("column {column}"))
}

pub(crate) fn key_hash(row: &impl Columns) -> Result<KeyHash, Report<MetaError>> {
    use error_stack::ResultExt;
    let bytes: &[u8] = row.get("key_hash")?;
    bytes
        .try_into()
        .map(KeyHash)
        .change_context(MetaError::Cdc)
        .attach("key_hash must be 32 bytes")
}

pub(crate) fn api_key(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    Ok(Change::PutKey {
        hash: key_hash(row)?,
        org: OrgId(row.get("org_id")?),
    })
}

/// Seqs are stored as bigint; the cast round-trips.
pub(crate) fn task(row: &impl Columns) -> Result<Task, Report<MetaError>> {
    let Json(input) = row.get("input")?;
    let outcome: Option<Json<Outcome>> = row.get("outcome")?;
    Ok(Task {
        model: model_id(row, "model_id")?,
        seq: Seq(row.get::<i64>("seq")? as u64),
        request: RequestId(row.get("request_id")?),
        org: OrgId(row.get("org_id")?),
        input,
        outcome: outcome.map(|Json(outcome)| outcome),
        created_at: row.get("created_at")?,
        completed_at: row.get("completed_at")?,
        trace_ctx: row.get("trace_ctx")?,
    })
}

// Ranks are stored as integer; the cast round-trips.
pub(crate) fn checkpoint(row: &impl Columns) -> Result<Checkpoint, Report<MetaError>> {
    let kind = match row.get::<&str>("kind")? {
        "training" => CheckpointKind::Training,
        "sampler" => CheckpointKind::Sampler,
        other => {
            return Err(Report::new(MetaError::Query).attach(format!("checkpoint kind {other}")));
        }
    };
    Ok(Checkpoint {
        id: RequestId(row.get("id")?),
        org: OrgId(row.get("org_id")?),
        model: model_id(row, "model_id")?,
        seq: Seq(row.get::<i64>("seq")? as u64),
        kind,
        name: row.get("name")?,
        inflight: row.get("inflight")?,
        prefix: row.get("prefix")?,
        base: row.get("base")?,
        base_revision: row.get("base_revision")?,
        lora_rank: row.get::<i32>("lora_rank")? as u32,
        expires_at: row.get("expires_at")?,
    })
}

/// How the `kind` column holds `kind`.
pub(crate) fn kind_text(kind: CheckpointKind) -> &'static str {
    match kind {
        CheckpointKind::Training => "training",
        CheckpointKind::Sampler => "sampler",
    }
}

// Quotas are stored as integers the table checks to be positive.
pub(crate) fn org(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    let quota = |value: i32| value as u32;
    Ok(Change::PutOrg {
        id: OrgId(row.get("id")?),
        quotas: Quotas {
            weight: quota(row.get("weight")?),
            max_models: row.get::<Option<i32>>("max_models")?.map(quota),
            max_pending_per_model: quota(row.get("max_pending_per_model")?),
            max_sampling_inflight: row.get::<Option<i32>>("max_sampling_inflight")?.map(quota),
        },
    })
}

// Tags are stored as a bigint the table checks to fit 32 bits.
pub(crate) fn server(row: &impl Columns) -> Result<Server, Report<MetaError>> {
    Ok(Server {
        id: ServerId(row.get("id")?),
        tag: row.get::<i64>("tag")? as u32,
        peer_addr: row.get("peer_addr")?,
        alive_until: row.get("alive_until")?,
    })
}

pub(crate) fn worker(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    let Json(bases) = row.get("bases")?;
    Ok(Change::PutWorker(Worker {
        id: WorkerId(row.get("id")?),
        addr: row.get("addr")?,
        bases,
    }))
}
