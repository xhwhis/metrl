use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU32;
use std::ops::Bound;
use std::time::{Duration, Instant, SystemTime};

use error_stack::Report;
use metrl_types::{
    Base, CheckpointKind, KeyHash, LoraLayers, ModelId, OrgId, Outcome, RequestId, Restore, Seq,
    ServerId, TaskInput, WorkerId,
};
use tokio::sync::watch;
use tokio_postgres::types::{FromSql, Json, Type};

use crate::MetaError;
use crate::pgoutput::{Relation, Value};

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

#[derive(Clone, Debug)]
pub struct Worker {
    pub id: WorkerId,
    pub addr: String,
    pub bases: Vec<Base>,
    pub max_engine_calls: NonZeroU32,
    /// Local monotonic deadline while the worker is considered alive; `None`
    /// once its row read expired.
    alive_until: Option<Instant>,
}

impl Worker {
    fn alive(&self, now: Instant) -> bool {
        self.alive_until.is_some_and(|until| until > now)
    }
}

/// A running server, as it recorded itself.
#[derive(Clone, Debug)]
pub struct Server {
    pub id: ServerId,
    /// What its sample request ids carry.
    pub tag: u32,
    /// Where other servers reach its peer service.
    pub peer_addr: String,
    /// Local monotonic deadline while the server is considered alive; `None`
    /// once its row read expired.
    alive_until: Option<Instant>,
}

impl Server {
    /// Whether this server's liveness deadline has not passed on the local
    /// monotonic clock.
    pub fn alive(&self) -> bool {
        self.alive_at(Instant::now())
    }

    /// Local monotonic deadline while this server is considered alive.
    pub fn alive_until(&self) -> Option<Instant> {
        self.alive_until
    }

    fn alive_at(&self, now: Instant) -> bool {
        self.alive_until.is_some_and(|until| until > now)
    }
}

/// Elapsed time since a database timestamp, anchored to a local monotonic
/// [`Instant`] when the row was read or its transaction committed. Keeps age
/// checks immune to wall-clock skew between Postgres and servers, and never
/// underflows when a row predates this process's boot.
#[derive(Clone, Copy, Debug)]
pub struct Since {
    /// How old the database timestamp was at `at`.
    age: Duration,
    /// Local monotonic instant when `age` was measured.
    at: Instant,
}

impl Since {
    fn from_age(at: Instant, age: Duration) -> Self {
        Self { age, at }
    }

    /// Time elapsed since the database timestamp.
    pub fn elapsed(self) -> Duration {
        self.age.saturating_add(self.at.elapsed())
    }
}

/// Local monotonic expiry of a checkpoint row, anchored to when it was read or
/// its transaction committed.
#[derive(Clone, Copy, Debug)]
enum Expiry {
    Never,
    Expired,
    At(Instant),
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
    /// When the task entered Postgres, anchored to the local monotonic clock.
    pub created_at: Since,
    /// When its outcome was recorded in Postgres, anchored to the local
    /// monotonic clock; `None` while the task is pending.
    pub completed_at: Option<Since>,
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
    pub lora_layers: LoraLayers,
    expiry: Expiry,
}

impl Checkpoint {
    /// An expired checkpoint reads as deleted before a sweep deletes it.
    fn live(&self, now: Instant) -> bool {
        match self.expiry {
            Expiry::Never => true,
            Expiry::Expired => false,
            Expiry::At(at) => at > now,
        }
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
    PutOrg {
        id: OrgId,
        quotas: Quotas,
    },
    DeleteOrg {
        id: OrgId,
    },
    PutKey {
        hash: KeyHash,
        org: OrgId,
    },
    DeleteKey {
        hash: KeyHash,
    },
    PutWorker {
        id: WorkerId,
        addr: String,
        bases: Vec<Base>,
        max_engine_calls: NonZeroU32,
        alive_for: Duration,
    },
    /// A worker renewal whose unchanged TOAST `bases` value Postgres omitted;
    /// keeps the cached bases.
    ExtendWorker {
        id: WorkerId,
        addr: String,
        max_engine_calls: NonZeroU32,
        alive_for: Duration,
    },
    DeleteWorker {
        id: WorkerId,
    },
    PutServer {
        id: ServerId,
        tag: u32,
        peer_addr: String,
        alive_for: Duration,
    },
    DeleteServer {
        id: ServerId,
    },
    PutTask {
        fields: TaskFields,
        created_age: Duration,
        completed_age: Option<Duration>,
    },
    DeleteTask {
        model: ModelId,
        seq: Seq,
    },
    PutCheckpoint {
        fields: CheckpointFields,
        /// `None` never expires; `Some(Duration::ZERO)` is already expired.
        expires_in: Option<Duration>,
    },
    DeleteCheckpoint {
        id: RequestId,
    },
    ClearOrgs,
    ClearKeys,
    ClearWorkers,
    ClearServers,
    ClearTasks,
    ClearCheckpoints,
}

impl State {
    /// Checks that every change in `pending` can apply without failing, so a
    /// transaction is never applied halfway to the view.
    pub(crate) fn check(&self, pending: &[Change]) -> Result<(), Report<MetaError>> {
        let mut cleared = false;
        let mut added = HashSet::new();
        let mut removed = HashSet::new();
        for change in pending {
            match change {
                Change::PutWorker { id, .. } => {
                    removed.remove(id);
                    added.insert(*id);
                }
                Change::DeleteWorker { id } => {
                    added.remove(id);
                    removed.insert(*id);
                }
                Change::ClearWorkers => {
                    cleared = true;
                    added.clear();
                    removed.clear();
                }
                Change::ExtendWorker { id, .. } => {
                    let present = added.contains(id)
                        || (!cleared && !removed.contains(id) && self.workers.contains_key(id));
                    if !present {
                        return Err(Report::new(MetaError::CDC)
                            .attach("workers.bases")
                            .attach(format!("unchanged value for unknown worker {}", id.0)));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn apply(
        &mut self, change: Change, received: Instant,
    ) -> Result<(), Report<MetaError>> {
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
            Change::PutWorker {
                id,
                addr,
                bases,
                max_engine_calls,
                alive_for,
            } => {
                self.workers.insert(
                    id,
                    Worker {
                        id,
                        addr,
                        bases,
                        max_engine_calls,
                        alive_until: deadline(received, alive_for),
                    },
                );
            }
            Change::ExtendWorker {
                id,
                addr,
                max_engine_calls,
                alive_for,
            } => {
                let Some(worker) = self.workers.get_mut(&id) else {
                    return Err(Report::new(MetaError::CDC)
                        .attach("workers.bases")
                        .attach(format!("unchanged value for unknown worker {}", id.0)));
                };
                worker.addr = addr;
                worker.max_engine_calls = max_engine_calls;
                worker.alive_until = deadline(received, alive_for);
            }
            Change::DeleteWorker { id } => {
                self.workers.remove(&id);
            }
            Change::PutServer {
                id,
                tag,
                peer_addr,
                alive_for,
            } => {
                self.servers.insert(
                    id,
                    Server {
                        id,
                        tag,
                        peer_addr,
                        alive_until: deadline(received, alive_for),
                    },
                );
            }
            Change::DeleteServer { id } => {
                self.servers.remove(&id);
            }
            Change::PutTask {
                fields,
                created_age,
                completed_age,
            } => self.put_task(fields.into_task(received, created_age, completed_age)),
            Change::DeleteTask { model, seq } => self.remove_task(model, seq),
            Change::PutCheckpoint { fields, expires_in } => {
                self.put_checkpoint(fields.into_checkpoint(received, expires_in));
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
        Ok(())
    }

    fn put_task(&mut self, task: Task) {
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
        // A replaced pending task was counted, so this cannot underflow.
        *count = *count + usize::from(pending)
            - usize::from(replaced.is_some_and(|task| task.outcome.is_none()));
    }

    fn remove_task(&mut self, model: ModelId, seq: Seq) {
        let Some(log) = self.tasks.get_mut(&model) else {
            return;
        };
        if let Some(task) = log.remove(&seq) {
            self.requests.remove(&task.request);
            if task.outcome.is_none() {
                *self
                    .pending
                    .get_mut(&model)
                    .expect("a pending task in the log was counted") -= 1;
            }
        }
        if log.is_empty() {
            self.tasks.remove(&model);
            self.pending.remove(&model);
        }
    }

    fn put_checkpoint(&mut self, checkpoint: Checkpoint) {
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
    /// Fails once the view may be more than [`STALE_AFTER`] behind the
    /// database, because revoked keys and removed workers may still appear.
    pub fn ensure_fresh(&self) -> Result<(), Report<MetaError>> {
        let fresh_at = self.0.borrow().fresh_at;
        match fresh_at.map(|at| at.elapsed()) {
            Some(elapsed) if elapsed <= STALE_AFTER => Ok(()),
            Some(elapsed) => {
                Err(Report::new(MetaError::UNAVAILABLE).attach(format!(
                    "control state last confirmed {}s ago",
                    elapsed.as_secs()
                )))
            }
            None => Err(Report::new(MetaError::UNAVAILABLE).attach("control state never loaded")),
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
        let now = Instant::now();
        self.0
            .borrow()
            .servers
            .values()
            .filter(|server| server.alive_at(now))
            .count()
    }

    /// Registered workers whose rows say they are alive.
    pub fn workers(&self) -> Vec<Worker> {
        let now = Instant::now();
        self.0
            .borrow()
            .workers
            .values()
            .filter(|worker| worker.alive(now))
            .cloned()
            .collect()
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
        let now = Instant::now();
        self.0
            .borrow()
            .checkpoints
            .get(&id)
            .filter(|checkpoint| checkpoint.org == *org && checkpoint.live(now))
            .cloned()
    }

    pub fn named_checkpoint(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
    ) -> Option<Checkpoint> {
        let now = Instant::now();
        let state = self.0.borrow();
        let key = CheckpointName {
            model,
            kind,
            name: name.to_owned(),
        };
        state
            .checkpoints
            .get(state.checkpoint_names.get(&key)?)
            .filter(|checkpoint| checkpoint.org == *org && checkpoint.live(now))
            .cloned()
    }

    /// The model's newest live inflight save.
    pub fn newest_inflight(&self, org: &OrgId, model: ModelId) -> Option<Checkpoint> {
        let now = Instant::now();
        let state = self.0.borrow();
        state
            .inflight
            .get(&model)?
            .values()
            .rev()
            .filter_map(|id| state.checkpoints.get(id))
            .find(|checkpoint| checkpoint.org == *org && checkpoint.live(now))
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

    /// Reads `name`, returning `Ok(None)` when a change stream omitted an
    /// unchanged TOAST value on an `UPDATE`.
    fn get_changed<'a, T: FromSql<'a>>(
        &'a self, name: &str,
    ) -> Result<Option<T>, Report<MetaError>> {
        self.get(name).map(Some)
    }
}

impl Columns for tokio_postgres::Row {
    fn get<'a, T: FromSql<'a>>(&'a self, name: &str) -> Result<T, Report<MetaError>> {
        use error_stack::ResultExt;
        self.try_get(name)
            .change_context(MetaError::QUERY)
            .attach_with(|| format!("column {name}"))
    }
}

pub(crate) struct ChangedRow<'r> {
    pub(crate) relation: &'r Relation,
    pub(crate) values: &'r [Value],
}

impl Columns for ChangedRow<'_> {
    fn get<'a, T: FromSql<'a>>(&'a self, name: &str) -> Result<T, Report<MetaError>> {
        self.get_changed(name)?.ok_or_else(|| {
            Report::new(MetaError::CDC)
                .attach(format!("{}.{name}", self.relation.table))
                .attach("value not sent")
        })
    }

    fn get_changed<'a, T: FromSql<'a>>(
        &'a self, name: &str,
    ) -> Result<Option<T>, Report<MetaError>> {
        let error =
            || Report::new(MetaError::CDC).attach(format!("{}.{name}", self.relation.table));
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
            Some(Value::Binary(bytes)) => T::from_sql(&ty, bytes).map(Some),
            Some(Value::Null) => T::from_sql_null(&ty).map(Some),
            Some(Value::Unchanged) => Ok(None),
            None => return Err(error().attach("value not sent")),
        }
        .map_err(|cause| error().attach(cause.to_string()))
    }
}

/// Model ids are stored as their text form.
pub(crate) fn model_id(row: &impl Columns, column: &str) -> Result<ModelId, Report<MetaError>> {
    use error_stack::ResultExt;
    row.get::<&str>(column)?
        .parse()
        .change_context(MetaError::QUERY)
        .attach_with(|| format!("column {column}"))
}

pub(crate) fn key_hash(row: &impl Columns) -> Result<KeyHash, Report<MetaError>> {
    use error_stack::ResultExt;
    let bytes: &[u8] = row.get("key_hash")?;
    bytes
        .try_into()
        .map(KeyHash)
        .change_context(MetaError::CDC)
        .attach("key_hash must be 32 bytes")
}

pub(crate) fn api_key(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    Ok(Change::PutKey {
        hash: key_hash(row)?,
        org: OrgId(row.get("org_id")?),
    })
}

pub(crate) struct TaskFields {
    model: ModelId,
    seq: Seq,
    request: RequestId,
    org: OrgId,
    input: TaskInput,
    outcome: Option<Outcome>,
    trace_ctx: Option<String>,
}

impl TaskFields {
    fn into_task(
        self, at: Instant, created_age: Duration, completed_age: Option<Duration>,
    ) -> Task {
        Task {
            model: self.model,
            seq: self.seq,
            request: self.request,
            org: self.org,
            input: self.input,
            outcome: self.outcome,
            created_at: Since::from_age(at, created_age),
            completed_at: completed_age.map(|age| Since::from_age(at, age)),
            trace_ctx: self.trace_ctx,
        }
    }
}

pub(crate) struct CheckpointFields {
    id: RequestId,
    org: OrgId,
    model: ModelId,
    seq: Seq,
    kind: CheckpointKind,
    name: Option<String>,
    inflight: bool,
    prefix: String,
    base: String,
    base_revision: String,
    lora_rank: u32,
    lora_layers: LoraLayers,
}

impl CheckpointFields {
    fn into_checkpoint(self, at: Instant, expires_in: Option<Duration>) -> Checkpoint {
        Checkpoint {
            id: self.id,
            org: self.org,
            model: self.model,
            seq: self.seq,
            kind: self.kind,
            name: self.name,
            inflight: self.inflight,
            prefix: self.prefix,
            base: self.base,
            base_revision: self.base_revision,
            lora_rank: self.lora_rank,
            lora_layers: self.lora_layers,
            expiry: expiry(at, expires_in),
        }
    }
}

// Seqs are stored as bigint; the cast round-trips.
fn task_fields(row: &impl Columns) -> Result<TaskFields, Report<MetaError>> {
    let Json(input) = row.get("input")?;
    let outcome: Option<Json<Outcome>> = row.get("outcome")?;
    Ok(TaskFields {
        model: model_id(row, "model_id")?,
        seq: Seq(row.get::<i64>("seq")? as u64),
        request: RequestId(row.get("request_id")?),
        org: OrgId(row.get("org_id")?),
        input,
        outcome: outcome.map(|Json(outcome)| outcome),
        trace_ctx: row.get("trace_ctx")?,
    })
}

pub(crate) fn scanned_task(row: &impl Columns, at: Instant) -> Result<Task, Report<MetaError>> {
    let fields = task_fields(row)?;
    let created_age = non_negative_secs(row.get("created_age")?);
    let completed_age = row
        .get::<Option<f64>>("completed_age")?
        .map(non_negative_secs);
    Ok(fields.into_task(at, created_age, completed_age))
}

pub(crate) fn scanned_task_change(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    Ok(Change::PutTask {
        fields: task_fields(row)?,
        created_age: non_negative_secs(row.get("created_age")?),
        completed_age: row
            .get::<Option<f64>>("completed_age")?
            .map(non_negative_secs),
    })
}

pub(crate) fn streamed_task(
    row: &ChangedRow<'_>, committed: SystemTime,
) -> Result<Change, Report<MetaError>> {
    let created_at: SystemTime = row.get("created_at")?;
    let completed_at: Option<SystemTime> = row.get("completed_at")?;
    Ok(Change::PutTask {
        fields: task_fields(row)?,
        created_age: committed
            .duration_since(created_at)
            .unwrap_or(Duration::ZERO),
        completed_age: completed_at
            .map(|at| committed.duration_since(at).unwrap_or(Duration::ZERO)),
    })
}

// Ranks are stored as integer; the cast round-trips.
fn checkpoint_fields(row: &impl Columns) -> Result<CheckpointFields, Report<MetaError>> {
    let kind = kind(row.get("kind")?)?;
    Ok(CheckpointFields {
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
        lora_layers: lora_layers(row)?,
    })
}

pub(crate) fn scanned_checkpoint(
    row: &impl Columns, at: Instant,
) -> Result<Checkpoint, Report<MetaError>> {
    let fields = checkpoint_fields(row)?;
    let expires_in = row.get::<Option<f64>>("expires_in")?.map(non_negative_secs);
    Ok(fields.into_checkpoint(at, expires_in))
}

pub(crate) fn scanned_checkpoint_change(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    Ok(Change::PutCheckpoint {
        fields: checkpoint_fields(row)?,
        expires_in: row.get::<Option<f64>>("expires_in")?.map(non_negative_secs),
    })
}

pub(crate) fn streamed_checkpoint(
    row: &ChangedRow<'_>, committed: SystemTime,
) -> Result<Change, Report<MetaError>> {
    let expires_at: Option<SystemTime> = row.get("expires_at")?;
    Ok(Change::PutCheckpoint {
        fields: checkpoint_fields(row)?,
        expires_in: expires_at.map(|at| at.duration_since(committed).unwrap_or(Duration::ZERO)),
    })
}

/// How the `kind` column holds `kind`.
pub(crate) fn kind_text(kind: CheckpointKind) -> &'static str {
    kind.as_str()
}

/// What a model's `source_adapter` and `source_optimizer` columns say its
/// trainer loads; the table never holds both true.
pub(crate) fn restore(adapter: bool, optimizer: bool) -> Restore {
    if adapter {
        Restore::Adapter
    } else {
        Restore::State { optimizer }
    }
}

pub(crate) fn lora_layers(row: &impl Columns) -> Result<LoraLayers, Report<MetaError>> {
    Ok(LoraLayers {
        mlp: row.get("train_mlp")?,
        attn: row.get("train_attn")?,
        unembed: row.get("train_unembed")?,
    })
}

/// The kind a `kind` column holds.
pub(crate) fn kind(text: &str) -> Result<CheckpointKind, Report<MetaError>> {
    [
        CheckpointKind::Training,
        CheckpointKind::Sampler,
        CheckpointKind::External,
    ]
    .into_iter()
    .find(|kind| kind_text(*kind) == text)
    .ok_or_else(|| Report::new(MetaError::QUERY).attach(format!("checkpoint kind {text}")))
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

/// Postgres epoch: 2000-01-01T00:00:00Z, matching `postgres-types`.
const PG_EPOCH_SECS: u64 = 946_684_800;

/// Converts a Postgres `TIMESTAMPTZ` wire value (microseconds since
/// 2000-01-01T00:00:00Z) to a [`SystemTime`] on the same scale `tokio-postgres`
/// decodes `TIMESTAMPTZ` columns into.
pub(crate) fn pg_timestamp(micros: i64) -> SystemTime {
    let epoch = SystemTime::UNIX_EPOCH + Duration::from_secs(PG_EPOCH_SECS);
    let offset = Duration::from_micros(micros.unsigned_abs());
    if micros < 0 {
        epoch - offset
    } else {
        epoch + offset
    }
}

fn deadline(at: Instant, alive_for: Duration) -> Option<Instant> {
    (!alive_for.is_zero())
        .then(|| at.checked_add(alive_for))
        .flatten()
}

fn expiry(at: Instant, expires_in: Option<Duration>) -> Expiry {
    match expires_in {
        None => Expiry::Never,
        Some(remaining) if remaining.is_zero() => Expiry::Expired,
        Some(remaining) => at.checked_add(remaining).map_or(Expiry::Never, Expiry::At),
    }
}

fn non_negative_secs(secs: f64) -> Duration {
    if secs.is_finite() && secs > 0.0 {
        Duration::try_from_secs_f64(secs).unwrap_or(Duration::ZERO)
    } else {
        Duration::ZERO
    }
}

// Tags are stored as a bigint the table checks to fit 32 bits.
pub(crate) fn scanned_server(row: &impl Columns, at: Instant) -> Result<Server, Report<MetaError>> {
    let alive_for = non_negative_secs(row.get("alive_for")?);
    Ok(Server {
        id: ServerId(row.get("id")?),
        tag: row.get::<i64>("tag")? as u32,
        peer_addr: row.get("peer_addr")?,
        alive_until: deadline(at, alive_for),
    })
}

pub(crate) fn scanned_server_change(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    Ok(Change::PutServer {
        id: ServerId(row.get("id")?),
        tag: row.get::<i64>("tag")? as u32,
        peer_addr: row.get("peer_addr")?,
        alive_for: non_negative_secs(row.get("alive_for")?),
    })
}

pub(crate) fn scanned_worker(row: &impl Columns) -> Result<Change, Report<MetaError>> {
    let Json(bases) = row.get::<Json<Vec<Base>>>("bases")?;
    let max_engine_calls = positive_u32(
        row.get::<i32>("max_engine_calls")?,
        "workers.max_engine_calls",
    )?;
    Ok(Change::PutWorker {
        id: WorkerId(row.get("id")?),
        addr: row.get("addr")?,
        bases,
        max_engine_calls,
        alive_for: non_negative_secs(row.get("alive_for")?),
    })
}

pub(crate) fn streamed_server(
    row: &ChangedRow<'_>, committed: SystemTime,
) -> Result<Change, Report<MetaError>> {
    let alive_until: SystemTime = row.get("alive_until")?;
    Ok(Change::PutServer {
        id: ServerId(row.get("id")?),
        tag: row.get::<i64>("tag")? as u32,
        peer_addr: row.get("peer_addr")?,
        alive_for: alive_until
            .duration_since(committed)
            .unwrap_or(Duration::ZERO),
    })
}

pub(crate) fn streamed_worker(
    row: &ChangedRow<'_>, committed: SystemTime,
) -> Result<Change, Report<MetaError>> {
    let id = WorkerId(row.get("id")?);
    let addr = row.get("addr")?;
    let max_engine_calls = positive_u32(
        row.get::<i32>("max_engine_calls")?,
        "workers.max_engine_calls",
    )?;
    let alive_until: SystemTime = row.get("alive_until")?;
    let alive_for = alive_until
        .duration_since(committed)
        .unwrap_or(Duration::ZERO);
    match row.get_changed::<Json<Vec<Base>>>("bases")? {
        Some(Json(bases)) => {
            Ok(Change::PutWorker {
                id,
                addr,
                bases,
                max_engine_calls,
                alive_for,
            })
        }
        None => {
            Ok(Change::ExtendWorker {
                id,
                addr,
                max_engine_calls,
                alive_for,
            })
        }
    }
}

fn positive_u32(value: i32, column: &'static str) -> Result<NonZeroU32, Report<MetaError>> {
    u32::try_from(value)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(|| Report::new(MetaError::CDC).attach(format!("{column} must be positive")))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::{Bytes, BytesMut};
    use metrl_types::Role;
    use tokio_postgres::types::ToSql;

    use super::*;
    use crate::pgoutput::Column;

    fn worker_relation() -> Relation {
        Relation {
            id: 1,
            table: "workers".to_owned(),
            columns: vec![
                Column {
                    name: "id".to_owned(),
                    type_oid: Type::UUID.oid(),
                },
                Column {
                    name: "addr".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "bases".to_owned(),
                    type_oid: Type::JSONB.oid(),
                },
                Column {
                    name: "max_engine_calls".to_owned(),
                    type_oid: Type::INT4.oid(),
                },
                Column {
                    name: "alive_until".to_owned(),
                    type_oid: Type::TIMESTAMPTZ.oid(),
                },
            ],
        }
    }

    fn server_relation() -> Relation {
        Relation {
            id: 2,
            table: "servers".to_owned(),
            columns: vec![
                Column {
                    name: "id".to_owned(),
                    type_oid: Type::UUID.oid(),
                },
                Column {
                    name: "tag".to_owned(),
                    type_oid: Type::INT8.oid(),
                },
                Column {
                    name: "peer_addr".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "alive_until".to_owned(),
                    type_oid: Type::TIMESTAMPTZ.oid(),
                },
            ],
        }
    }

    fn encode(ty: &Type, value: &(impl ToSql + Sync)) -> Value {
        let mut out = BytesMut::new();
        value
            .to_sql(ty, &mut out)
            .expect("test values encode in postgres binary format");
        Value::Binary(out.freeze())
    }

    // Catches a periodic worker renewal whose TOASTed `bases` Postgres omitted
    // forcing a CDC resync, dropping the cached bases, failing to resync when
    // the worker is unknown, or comparing Postgres's `alive_until` with the
    // local wall clock instead of arrival time (breaking under clock skew or a
    // lagging view).
    #[test]
    fn worker_renewal_preserves_toasted_bases_and_ignores_clock_skew() {
        let relation = worker_relation();
        let id = WorkerId(
            FromSql::from_sql(&Type::UUID, &[7_u8; 16]).expect("16 bytes decode as a UUID"),
        );
        let bases = vec![Base {
            name: "mock".to_owned(),
            revision: "rev1".to_owned(),
            arch: "mock".to_owned(),
            tokenizer_id: "mock".to_owned(),
            max_context_length: 4096,
            max_lora_rank: 32,
            roles: vec![Role::Trainer, Role::Sampler],
            lora_modules: Arc::default(),
        }];
        let local_now = SystemTime::now();
        let received = Instant::now();
        // Postgres clock 2h ahead of local clock, row already expired on DB.
        let ahead_committed = local_now + Duration::from_secs(7200);
        let ahead_expired = ahead_committed - Duration::from_secs(5);
        // Postgres clock 2h behind local clock (or a view far behind), row
        // renewed for 30s on DB.
        let behind_committed = local_now - Duration::from_secs(7200);
        let behind_renewed = behind_committed + Duration::from_secs(30);

        let (tx, rx) = watch::channel(State::default());
        let view = View(rx);

        // An omitted TOAST value for an unknown worker must fail so CDC
        // resyncs.
        let values = [
            Value::Binary(Bytes::from_static(&[7_u8; 16])),
            encode(&Type::TEXT, &"127.0.0.1:7591"),
            Value::Unchanged,
            encode(&Type::INT4, &16_i32),
            encode(&Type::TIMESTAMPTZ, &behind_renewed),
        ];
        let unknown = streamed_worker(
            &ChangedRow {
                relation: &relation,
                values: &values,
            },
            behind_committed,
        )
        .expect("unchanged bases decodes as ExtendWorker");
        let mut missing = false;
        tx.send_modify(|state| missing = state.apply(unknown, received).is_err());
        assert!(missing, "unknown worker renewal must request a CDC resync");

        // Initial insert expired in Postgres must stay hidden even though
        // `alive_until` is hours ahead of local `SystemTime::now()`.
        let insert_values = [
            Value::Binary(Bytes::from_static(&[7_u8; 16])),
            encode(&Type::TEXT, &"127.0.0.1:7591"),
            encode(&Type::JSONB, &Json(&bases)),
            encode(&Type::INT4, &16_i32),
            encode(&Type::TIMESTAMPTZ, &ahead_expired),
        ];
        let inserted = streamed_worker(
            &ChangedRow {
                relation: &relation,
                values: &insert_values,
            },
            ahead_committed,
        )
        .expect("full worker row decodes");
        tx.send_modify(|state| {
            state
                .apply(inserted, received)
                .expect("inserting a worker always succeeds");
        });
        assert!(
            view.workers().is_empty(),
            "expired worker must not appear live even when DB clock is ahead"
        );

        // Renewal omitting TOASTed `bases` with DB clock hours behind local
        // clock must still appear live from arrival time and keep `bases`.
        let extended = streamed_worker(
            &ChangedRow {
                relation: &relation,
                values: &values,
            },
            behind_committed,
        )
        .expect("unchanged bases decodes as ExtendWorker");
        tx.send_modify(|state| {
            state
                .apply(extended, received)
                .expect("extending a known worker keeps its bases");
        });
        let live = view.workers();
        assert_eq!(
            live.len(),
            1,
            "renewed worker must appear live despite skew"
        );
        assert_eq!(live[0].id, id, "worker id must match");
        assert_eq!(live[0].bases, bases, "TOASTed bases must stay intact");
        assert_eq!(
            live[0].max_engine_calls.get(),
            16,
            "worker max_engine_calls must round-trip across renewals"
        );
        assert!(
            live[0].alive_until.is_some_and(|until| until > received),
            "alive_until must run forward from arrival on the local monotonic clock"
        );
    }

    // Catches server liveness comparing `alive_until` against local wall time
    // instead of arrival time, or `pg_timestamp` diverging from
    // `tokio-postgres`.
    #[test]
    fn server_liveness_ignores_clock_skew_and_pg_timestamp_matches_wire() {
        let local_now = SystemTime::now();
        let received = Instant::now();
        let ahead_committed = local_now + Duration::from_secs(7200);
        let ahead_expired = ahead_committed - Duration::from_secs(5);
        let behind_committed = local_now - Duration::from_secs(7200);
        let behind_renewed = behind_committed + Duration::from_secs(30);

        let (tx, rx) = watch::channel(State::default());
        let view = View(rx);
        let servers = server_relation();
        let dead_server_values = [
            Value::Binary(Bytes::from_static(&[8_u8; 16])),
            encode(&Type::INT8, &101_i64),
            encode(&Type::TEXT, &"127.0.0.1:7601"),
            encode(&Type::TIMESTAMPTZ, &ahead_expired),
        ];
        let live_server_values = [
            Value::Binary(Bytes::from_static(&[9_u8; 16])),
            encode(&Type::INT8, &202_i64),
            encode(&Type::TEXT, &"127.0.0.1:7602"),
            encode(&Type::TIMESTAMPTZ, &behind_renewed),
        ];
        let dead_server = streamed_server(
            &ChangedRow {
                relation: &servers,
                values: &dead_server_values,
            },
            ahead_committed,
        )
        .expect("dead server row decodes");
        let live_server = streamed_server(
            &ChangedRow {
                relation: &servers,
                values: &live_server_values,
            },
            behind_committed,
        )
        .expect("live server row decodes");
        tx.send_modify(|state| {
            state
                .apply(dead_server, received)
                .expect("applying dead server succeeds");
            state
                .apply(live_server, received)
                .expect("applying live server succeeds");
        });
        assert_eq!(
            view.live_servers(),
            1,
            "only the live server must count regardless of DB clock skew"
        );
        assert!(
            !view
                .server_by_tag(101)
                .expect("dead server row stays in view")
                .alive(),
            "expired server must report not alive even when DB clock is ahead"
        );
        assert!(
            view.server_by_tag(202)
                .expect("live server row stays in view")
                .alive(),
            "live server must report alive even when DB clock is behind"
        );

        for micros in [0_i64, 1_234_567_890_123, -1_234_567_890] {
            let decoded: SystemTime = FromSql::from_sql(&Type::TIMESTAMPTZ, &micros.to_be_bytes())
                .expect("8-byte big-endian i64 decodes as TIMESTAMPTZ");
            assert_eq!(
                pg_timestamp(micros),
                decoded,
                "pg_timestamp must match tokio-postgres TIMESTAMPTZ scale"
            );
        }
    }

    fn task_relation() -> Relation {
        Relation {
            id: 3,
            table: "tasks".to_owned(),
            columns: vec![
                Column {
                    name: "model_id".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "seq".to_owned(),
                    type_oid: Type::INT8.oid(),
                },
                Column {
                    name: "request_id".to_owned(),
                    type_oid: Type::UUID.oid(),
                },
                Column {
                    name: "org_id".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "input".to_owned(),
                    type_oid: Type::JSONB.oid(),
                },
                Column {
                    name: "outcome".to_owned(),
                    type_oid: Type::JSONB.oid(),
                },
                Column {
                    name: "created_at".to_owned(),
                    type_oid: Type::TIMESTAMPTZ.oid(),
                },
                Column {
                    name: "completed_at".to_owned(),
                    type_oid: Type::TIMESTAMPTZ.oid(),
                },
                Column {
                    name: "trace_ctx".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
            ],
        }
    }

    fn checkpoint_relation() -> Relation {
        Relation {
            id: 4,
            table: "checkpoints".to_owned(),
            columns: vec![
                Column {
                    name: "id".to_owned(),
                    type_oid: Type::UUID.oid(),
                },
                Column {
                    name: "org_id".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "model_id".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "seq".to_owned(),
                    type_oid: Type::INT8.oid(),
                },
                Column {
                    name: "kind".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "name".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "inflight".to_owned(),
                    type_oid: Type::BOOL.oid(),
                },
                Column {
                    name: "prefix".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "base".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "base_revision".to_owned(),
                    type_oid: Type::TEXT.oid(),
                },
                Column {
                    name: "lora_rank".to_owned(),
                    type_oid: Type::INT4.oid(),
                },
                Column {
                    name: "train_mlp".to_owned(),
                    type_oid: Type::BOOL.oid(),
                },
                Column {
                    name: "train_attn".to_owned(),
                    type_oid: Type::BOOL.oid(),
                },
                Column {
                    name: "train_unembed".to_owned(),
                    type_oid: Type::BOOL.oid(),
                },
                Column {
                    name: "expires_at".to_owned(),
                    type_oid: Type::TIMESTAMPTZ.oid(),
                },
            ],
        }
    }

    fn checkpoint_row(
        model: ModelId, id: &[u8; 16], seq: i64, name: &str, expires_at: Value,
    ) -> [Value; 15] {
        [
            Value::Binary(Bytes::copy_from_slice(id)),
            encode(&Type::TEXT, &"alpha"),
            encode(&Type::TEXT, &model.to_string()),
            encode(&Type::INT8, &seq),
            encode(&Type::TEXT, &"training"),
            encode(&Type::TEXT, &name),
            encode(&Type::BOOL, &false),
            encode(&Type::TEXT, &"orgs/alpha/checkpoints/p/"),
            encode(&Type::TEXT, &"mock"),
            encode(&Type::TEXT, &"rev1"),
            encode(&Type::INT4, &8_i32),
            encode(&Type::BOOL, &true),
            encode(&Type::BOOL, &true),
            encode(&Type::BOOL, &true),
            expires_at,
        ]
    }

    // Catches `tasks.created_at` and `tasks.completed_at` comparing Postgres
    // timestamps against the local wall clock instead of anchoring them to the
    // commit time on the local monotonic clock.
    #[test]
    fn task_ages_ignore_clock_skew() {
        let local_now = SystemTime::now();
        let received = Instant::now();
        let ahead = local_now + Duration::from_secs(7200);
        let behind = local_now - Duration::from_secs(7200);
        let model: ModelId = "00000000-0000-0000-0000-000000000001:train:0"
            .parse()
            .expect("fixed model id parses");

        let (tx, rx) = watch::channel(State::default());
        let view = View(rx);
        let tasks = task_relation();
        let done = Outcome::OptimStep {
            metrics: BTreeMap::new(),
        };
        let task_row = |seq: i64, id: &[u8; 16], created: SystemTime, completed: SystemTime| {
            [
                encode(&Type::TEXT, &model.to_string()),
                encode(&Type::INT8, &seq),
                Value::Binary(Bytes::copy_from_slice(id)),
                encode(&Type::TEXT, &"alpha"),
                encode(&Type::JSONB, &Json(&TaskInput::ForwardBackward)),
                encode(&Type::JSONB, &Json(&done)),
                encode(&Type::TIMESTAMPTZ, &created),
                encode(&Type::TIMESTAMPTZ, &completed),
                Value::Null,
            ]
        };

        // DB clock 2h ahead, task completed 3605s before commit and created
        // 4000s before commit: both must already report their full age even
        // though the raw timestamps sit well ahead of local
        // `SystemTime::now()`.
        let old_values = task_row(
            1,
            &[1_u8; 16],
            ahead - Duration::from_secs(4000),
            ahead - Duration::from_secs(3605),
        );
        // DB clock 2h behind, task just completed at commit time: elapsed age
        // must stay near zero instead of looking 2h expired.
        let fresh_values = task_row(2, &[2_u8; 16], behind, behind);
        let changes = [
            streamed_task(
                &ChangedRow {
                    relation: &tasks,
                    values: &old_values,
                },
                ahead,
            )
            .expect("old task decodes"),
            streamed_task(
                &ChangedRow {
                    relation: &tasks,
                    values: &fresh_values,
                },
                behind,
            )
            .expect("fresh task decodes"),
        ];

        tx.send_modify(|state| {
            for change in changes {
                state
                    .apply(change, received)
                    .expect("applying streamed task succeeds");
            }
        });

        let old = view.task(model, Seq(1)).expect("old task in view");
        assert!(
            old.created_at.elapsed() >= Duration::from_secs(4000),
            "created_at age must reflect DB elapsed time even when DB clock is ahead"
        );
        assert!(
            old.completed_at.expect("old task is completed").elapsed() >= Duration::from_secs(3605),
            "completed_at age must expire even when DB clock is ahead"
        );
        let fresh = view.task(model, Seq(2)).expect("fresh task in view");
        assert!(
            fresh.created_at.elapsed() < Duration::from_secs(60),
            "fresh task must not look old when DB clock is behind"
        );
        assert!(
            fresh
                .completed_at
                .expect("fresh task is completed")
                .elapsed()
                < Duration::from_secs(60),
            "fresh completed task must not expire when DB clock is behind"
        );
    }

    // Catches `checkpoints.expires_at` comparing Postgres timestamps against
    // the local wall clock instead of anchoring expiry to the commit time on
    // the local monotonic clock.
    #[test]
    fn checkpoint_expiry_ignores_clock_skew() {
        let local_now = SystemTime::now();
        let received = Instant::now();
        let ahead = local_now + Duration::from_secs(7200);
        let behind = local_now - Duration::from_secs(7200);
        let org = OrgId("alpha".to_owned());
        let model: ModelId = "00000000-0000-0000-0000-000000000001:train:0"
            .parse()
            .expect("fixed model id parses");

        let (tx, rx) = watch::channel(State::default());
        let view = View(rx);
        let checkpoints = checkpoint_relation();
        let request_id = |bytes: &[u8; 16]| {
            RequestId(FromSql::from_sql(&Type::UUID, bytes).expect("16 bytes decode as a UUID"))
        };
        let (expired_id, live_id, permanent_id) = (
            request_id(&[3_u8; 16]),
            request_id(&[4_u8; 16]),
            request_id(&[5_u8; 16]),
        );
        let expired_values = checkpoint_row(
            model,
            &[3_u8; 16],
            1,
            "expired",
            encode(&Type::TIMESTAMPTZ, &(ahead - Duration::from_secs(5))),
        );
        let live_values = checkpoint_row(
            model,
            &[4_u8; 16],
            2,
            "live",
            encode(&Type::TIMESTAMPTZ, &(behind + Duration::from_secs(60))),
        );
        let permanent_values = checkpoint_row(model, &[5_u8; 16], 3, "permanent", Value::Null);
        let changes = [
            streamed_checkpoint(
                &ChangedRow {
                    relation: &checkpoints,
                    values: &expired_values,
                },
                ahead,
            )
            .expect("expired checkpoint decodes"),
            streamed_checkpoint(
                &ChangedRow {
                    relation: &checkpoints,
                    values: &live_values,
                },
                behind,
            )
            .expect("live checkpoint decodes"),
            streamed_checkpoint(
                &ChangedRow {
                    relation: &checkpoints,
                    values: &permanent_values,
                },
                behind,
            )
            .expect("permanent checkpoint decodes"),
        ];

        tx.send_modify(|state| {
            for change in changes {
                state
                    .apply(change, received)
                    .expect("applying streamed checkpoint succeeds");
            }
        });

        assert!(
            view.checkpoint(&org, expired_id).is_none()
                && view
                    .named_checkpoint(&org, model, CheckpointKind::Training, "expired")
                    .is_none(),
            "expired checkpoint must stay hidden even when DB clock is ahead"
        );
        assert!(
            view.checkpoint(&org, live_id).is_some()
                && view
                    .named_checkpoint(&org, model, CheckpointKind::Training, "live")
                    .is_some(),
            "live checkpoint must stay visible even when DB clock is behind"
        );
        assert!(
            view.checkpoint(&org, permanent_id).is_some(),
            "checkpoint without expiry must stay visible"
        );
    }

    // Catches CDC applying half of a failing transaction when `ExtendWorker`
    // misses, or leaving empty per-model buckets after sweeping a model's last
    // task.
    #[test]
    fn commit_check_is_atomic_and_remove_task_reclaims_empty_models() {
        let received = Instant::now();
        let mut state = State::default();
        let existing = WorkerId(
            FromSql::from_sql(&Type::UUID, &[1_u8; 16]).expect("16 bytes decode as a UUID"),
        );
        let unknown = WorkerId(
            FromSql::from_sql(&Type::UUID, &[2_u8; 16]).expect("16 bytes decode as a UUID"),
        );
        let extend = |id, addr: &str| {
            Change::ExtendWorker {
                id,
                addr: addr.to_owned(),
                max_engine_calls: NonZeroU32::MIN,
                alive_for: Duration::from_secs(30),
            }
        };
        state
            .apply(
                Change::PutWorker {
                    id: existing,
                    addr: "127.0.0.1:7591".to_owned(),
                    bases: Vec::new(),
                    max_engine_calls: NonZeroU32::MIN,
                    alive_for: Duration::from_secs(30),
                },
                received,
            )
            .expect("inserting a worker succeeds");

        // Deleting an existing worker and extending an unknown (or
        // just-deleted) worker in the same transaction must fail pre-validation
        // without mutating `state`.
        assert!(
            state
                .check(&[
                    Change::DeleteWorker { id: existing },
                    extend(unknown, "127.0.0.1:7592"),
                ])
                .is_err(),
            "unknown ExtendWorker must fail pre-validation"
        );
        assert!(
            state
                .check(&[
                    Change::DeleteWorker { id: existing },
                    extend(existing, "127.0.0.1:7591"),
                ])
                .is_err(),
            "ExtendWorker after DeleteWorker in the same batch must fail pre-validation"
        );
        assert!(
            state
                .check(&[
                    Change::PutWorker {
                        id: unknown,
                        addr: "127.0.0.1:7592".to_owned(),
                        bases: Vec::new(),
                        max_engine_calls: NonZeroU32::MIN,
                        alive_for: Duration::from_secs(30),
                    },
                    extend(unknown, "127.0.0.1:7592"),
                ])
                .is_ok(),
            "ExtendWorker after PutWorker in the same batch must pass pre-validation"
        );
        assert!(
            state.workers.contains_key(&existing),
            "failed check must leave existing workers untouched"
        );

        let model: ModelId = "01960000-0000-7000-8000-000000000010:train:0"
            .parse()
            .expect("valid model id");
        let request = RequestId(
            FromSql::from_sql(&Type::UUID, &[3_u8; 16]).expect("16 bytes decode as a UUID"),
        );
        state
            .apply(
                Change::PutTask {
                    fields: TaskFields {
                        model,
                        seq: Seq(1),
                        request,
                        org: OrgId("alpha".to_owned()),
                        input: TaskInput::ForwardBackward,
                        outcome: None,
                        trace_ctx: None,
                    },
                    created_age: Duration::ZERO,
                    completed_age: None,
                },
                received,
            )
            .expect("inserting a task succeeds");
        state
            .apply(Change::DeleteTask { model, seq: Seq(1) }, received)
            .expect("deleting a task succeeds");
        assert!(
            !state.tasks.contains_key(&model) && !state.pending.contains_key(&model),
            "deleting a model's last task must remove empty per-model entries"
        );
    }
}
