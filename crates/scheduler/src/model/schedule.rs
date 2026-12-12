use std::time::{Duration, Instant};

use crate::model::state::Task;
use crate::model::{Effect, Event, State};

/// How long a missing seq may block later tasks before the owner fails it and
/// moves on. The SDK sends seqs in order and retries 429s for at most 5
/// minutes, so a gap this old means the request was rejected or dropped.
const GAP_TIMEOUT: Duration = Duration::from_secs(600);

/// Applies `event` at `now` and returns what the actor must do. Timers that
/// are due fire before the event, so the effects, in order, do not depend on
/// when [`Event::Tick`]s arrive.
pub fn on_event(state: &mut State, now: Instant, event: Event) -> Vec<Effect> {
    let mut effects: Vec<Effect> = fail_missing(state, now).into_iter().collect();
    match event {
        Event::OwnershipAcquired {
            generation,
            applied,
        } => {
            state.owned = Some(generation);
            state.applied = applied;
            state.tasks.clear();
        }
        Event::OwnershipLost => {
            state.owned = None;
            state.tasks.clear();
        }
        Event::TaskArrived {
            seq,
            request,
            waited,
        } => {
            if state.owned.is_some() && seq > state.applied {
                let due = now + GAP_TIMEOUT.saturating_sub(waited);
                state
                    .tasks
                    .entry(seq)
                    .or_insert(Task::Waiting { request, due });
            }
        }
        Event::Executed { seq, generation } => {
            if state.owned == Some(generation)
                && matches!(state.tasks.get(&seq), Some(Task::Running))
            {
                state.tasks.remove(&seq);
                state.applied = seq;
            }
        }
        Event::MissingFailed { seq, generation } => {
            if state.owned == Some(generation)
                && matches!(state.tasks.get(&seq), Some(Task::Failing))
            {
                state.tasks.remove(&seq);
                state.applied = seq;
            }
        }
        Event::MissingArrived {
            seq,
            request,
            generation,
        } => {
            if state.owned == Some(generation)
                && matches!(state.tasks.get(&seq), Some(Task::Failing))
            {
                state.tasks.insert(seq, Task::Waiting { request, due: now });
            }
        }
        Event::Tick => {}
    }
    effects.extend(advance(state));
    // A task that arrived behind a gap already past its timeout, or a second
    // missing seq uncovered as the first one failed, fires now.
    effects.extend(fail_missing(state, now));
    state.assert_invariants();
    effects
}

/// When the actor must send [`Event::Tick`] next: once the earliest task
/// behind a missing seq has waited the gap timeout.
pub fn next_deadline(state: &State) -> Option<Instant> {
    if state.tasks.contains_key(&state.next()) {
        return None;
    }
    state
        .tasks
        .values()
        .filter_map(|task| {
            match task {
                Task::Waiting { due, .. } => Some(*due),
                Task::Running | Task::Failing => None,
            }
        })
        .min()
}

/// Fails the missing seq right after `applied` once a waiting task behind it
/// has waited the gap timeout.
fn fail_missing(state: &mut State, now: Instant) -> Option<Effect> {
    let generation = state.owned?;
    let deadline = next_deadline(state)?;
    if now < deadline {
        return None;
    }
    let seq = state.next();
    state.tasks.insert(seq, Task::Failing);
    Some(Effect::FailMissing { seq, generation })
}

/// Dispatches the next task once it is waiting.
fn advance(state: &mut State) -> Option<Effect> {
    let generation = state.owned?;
    let next = state.next();
    let Some(Task::Waiting { request, .. }) = state.tasks.get(&next) else {
        return None;
    };
    let request = *request;
    state.tasks.insert(next, Task::Running);
    Some(Effect::Execute {
        seq: next,
        request,
        generation,
    })
}
