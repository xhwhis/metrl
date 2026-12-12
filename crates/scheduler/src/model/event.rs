use std::time::Duration;

use metrl_types::{Generation, RequestId, Seq};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Event {
    /// This server won the model's lease. `applied` is the log position
    /// recorded with it. The actor then feeds every task after `applied`
    /// from a scan of the log, because the scheduler keeps no tasks across
    /// ownership changes. Each takeover carries a new generation.
    OwnershipAcquired {
        generation: Generation,
        applied: Seq,
    },
    /// This server no longer holds the lease; nothing runs until it wins it
    /// again.
    OwnershipLost,
    /// A pending task in the log, from the takeover scan or CDC. Tasks may
    /// repeat and arrive out of order. `waited` is how long ago it entered the
    /// log, so a gap's age survives a takeover.
    TaskArrived {
        seq: Seq,
        request: RequestId,
        waited: Duration,
    },
    /// The task dispatched by [`Effect::Execute`] finished, and its result,
    /// success or failure, is recorded.
    Executed { seq: Seq, generation: Generation },
    /// The missing seq named by [`Effect::FailMissing`] is recorded as failed
    /// in the log and `applied` advanced to it.
    MissingFailed { seq: Seq, generation: Generation },
    /// [`Effect::FailMissing`] found that `seq` had already entered the log,
    /// so it was not failed and must run as `request`.
    MissingArrived {
        seq: Seq,
        request: RequestId,
        generation: Generation,
    },
    /// Time passed; the actor sends it at
    /// [`next_deadline`](super::next_deadline).
    Tick,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Effect {
    /// Run the task, then record its result, success or failure, together
    /// with `applied = seq`, fenced by `generation`, and report
    /// [`Event::Executed`]. A failed task is a no-op in the log.
    Execute {
        seq: Seq,
        request: RequestId,
        generation: Generation,
    },
    /// Record `seq`, which never arrived while later tasks waited, as a failed
    /// task together with `applied = seq`, fenced by `generation`, and report
    /// [`Event::MissingFailed`]. If `seq` entered the log first, leave it and
    /// report [`Event::MissingArrived`] once it is in the view.
    FailMissing { seq: Seq, generation: Generation },
}
