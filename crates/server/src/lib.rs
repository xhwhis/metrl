//! Model actors, CDC view, leases, worker clients, and peer gRPC.

mod checkpoint;
mod error;
mod external;
mod model;
mod observe;
mod peer;
mod registry;
mod sampling;
mod session;
mod sweep;
mod training;

pub use error::ServerError;
pub use external::{SignedUrls, Started};
pub use metrl_meta::{
    CheckpointCursor, CheckpointPage, CheckpointRecord, CheckpointSearchPage,
    CheckpointSearchQuery, CopyTarget, SessionCursor, SessionInfo, SessionSearchPage,
    SessionSearchQuery, SessionStatus, SessionStatusFilter, SessionSummary, TrainingRunPage,
    TrainingRunRecord,
};
pub use model::own_models;
pub use observe::observe;
pub use peer::{join, stay};
pub use registry::{Registration, Workers, registration};
pub use sampling::{
    CompletionState, FutureCompletion, FuturesBatch, FuturesPoll, MAX_PREV_CURSOR, SampleResult,
    SamplerRecord, Sampling, peer_service,
};
pub use session::{NewSessionMeta, Sessions};
pub use sweep::sweep;
pub use training::{NewModel, Training, TrainingResult, WeightsInfo};
