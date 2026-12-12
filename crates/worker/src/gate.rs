//! Shares a worker's engine among the orgs whose calls wait for it.
//!
//! At most `max_engine_calls` calls run in the engine at once; the engine runs
//! its compute on one thread in arrival order, so a call let in early is a
//! call served early. The rest wait in one queue per org, and each place that
//! frees goes to the next org by smooth weighted round robin: while orgs of
//! weight 3 and 1 both wait, they get places in the order 3, 3, 1, 3. Within
//! an org, calls go in arrival order.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use error_stack::Report;
use metrl_proto::worker;
use metrl_telemetry::metric;
use metrl_types::OrgId;

use crate::WorkerError;
use crate::sync::{Mutex, oneshot};

/// What an engine call does, the `kind` label on the gate's metrics.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Sample,
    Train,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Sample => "sample",
            Kind::Train => "train",
        }
    }
}

pub(crate) struct Gate {
    state: Mutex<State>,
}

struct State {
    /// Places no call holds. A place frees only when no call waits, so while
    /// one is free, no call waits.
    free: usize,
    /// Orgs with waiting calls, in the order their first waiting call came.
    waiting: Vec<Queue>,
}

struct Queue {
    org: OrgId,
    weight: u32,
    /// What the round robin owes the org.
    credit: i64,
    /// Each call's end of the channel its place comes on; a call that gave up
    /// has closed its own end.
    calls: VecDeque<oneshot::Sender<()>>,
}

/// How a [`Place`] ended when dropped.
enum Outcome {
    /// Passed to [`Place::finish`] with `Ok`.
    Ok,
    /// Passed to [`Place::finish`] with `Err`, or dropped without calling
    /// `finish` or `release`.
    Error,
    /// Returned via [`Place::release`] before starting an engine call.
    Released,
}

/// A place in the engine, which goes to the next waiting call when dropped.
/// It owns its gate, so a call can keep it after the request that took it is
/// cancelled, for as long as the engine still runs the call. While it is held
/// the engine runs the call, so its lifetime is the call's duration.
pub(crate) struct Place {
    gate: Arc<Gate>,
    kind: Kind,
    started: Instant,
    outcome: Outcome,
}

impl Place {
    /// Passes on the place once the engine call it was taken for returned
    /// `result`, which it records.
    pub(crate) fn finish<T, E>(mut self, result: Result<T, E>) -> Result<T, E> {
        self.outcome = if result.is_ok() {
            Outcome::Ok
        } else {
            Outcome::Error
        };
        result
    }

    /// Gives up the place before starting an engine call, passing it on
    /// without recording an engine call duration or error.
    pub(crate) fn release(mut self) {
        self.outcome = Outcome::Released;
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let kind = self.kind.label();
        metrics::gauge!(metric::ENGINE_CALLS_INFLIGHT, "kind" => kind).decrement(1.0);
        let status = match self.outcome {
            Outcome::Ok => Some("ok"),
            Outcome::Error => Some("error"),
            Outcome::Released => None,
        };
        if let Some(status) = status {
            metrics::histogram!(
                metric::ENGINE_CALL_DURATION_SECONDS,
                "kind" => kind,
                "status" => status,
            )
            .record(self.started.elapsed());
        }
        self.gate.pass();
    }
}

/// A call waiting for its place. Dropped before the place comes, it gives up
/// its turn; dropped after, it passes the place on.
struct Waiting<'a> {
    gate: &'a Gate,
    kind: Kind,
    place: oneshot::Receiver<()>,
    arrived: bool,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        metrics::gauge!(metric::GATE_WAITING, "kind" => self.kind.label()).decrement(1.0);
        if self.arrived {
            return;
        }
        // Closed first, so no place can arrive after the check.
        self.place.close();
        if self.place.try_recv().is_ok() {
            self.gate.pass();
        }
    }
}

impl Gate {
    pub(crate) fn new(max_engine_calls: NonZeroUsize) -> Self {
        Self {
            state: Mutex::new(State {
                free: max_engine_calls.get(),
                waiting: Vec::new(),
            }),
        }
    }

    /// A place in the engine for a `kind` call of `tenant`, once the round
    /// robin gives it one.
    pub(crate) async fn enter(self: &Arc<Self>, kind: Kind, tenant: &worker::Tenant) -> Place {
        let started = Instant::now();
        if let Some(place) = self.admit(tenant) {
            metrics::gauge!(metric::GATE_WAITING, "kind" => kind.label()).increment(1.0);
            let mut waiting = Waiting {
                gate: self,
                kind,
                place,
                arrived: false,
            };
            (&mut waiting.place)
                .await
                .expect("a waiting call's channel is dropped only once its place is sent");
            waiting.arrived = true;
            metrics::histogram!(metric::GATE_WAIT_SECONDS, "kind" => kind.label())
                .record(started.elapsed());
        }
        metrics::gauge!(metric::ENGINE_CALLS_INFLIGHT, "kind" => kind.label()).increment(1.0);
        Place {
            gate: Arc::clone(self),
            kind,
            started: Instant::now(),
            outcome: Outcome::Error,
        }
    }

    /// Takes a free place, or queues the call and returns the channel its
    /// place comes on.
    fn admit(&self, tenant: &worker::Tenant) -> Option<oneshot::Receiver<()>> {
        let mut state = self.state.lock();
        if state.free > 0 {
            state.free -= 1;
            return None;
        }
        let (sender, place) = oneshot::channel();
        state.push(tenant, sender);
        drop(state);
        Some(place)
    }

    /// Hands a place given back to the next waiting call, or frees it.
    fn pass(&self) {
        let mut state = self.state.lock();
        while let Some(call) = state.next() {
            // The call may have given up since `next` looked.
            if call.send(()).is_ok() {
                return;
            }
        }
        state.free += 1;
    }
}

impl State {
    fn push(&mut self, tenant: &worker::Tenant, call: oneshot::Sender<()>) {
        match self
            .waiting
            .iter_mut()
            .find(|queue| queue.org.0 == tenant.org_id)
        {
            Some(queue) => {
                queue.weight = tenant.weight;
                queue.calls.push_back(call);
            }
            None => {
                self.waiting.push(Queue {
                    org: OrgId(tenant.org_id.clone()),
                    weight: tenant.weight,
                    credit: 0,
                    calls: VecDeque::from([call]),
                });
            }
        }
    }

    /// The next waiting call by smooth weighted round robin: each org with a
    /// waiting call gains its weight, the one owed most goes, the earliest on
    /// a tie, and pays back the weights of all of them. An org that goes
    /// leaves the others owed what it took, so credit is bounded first;
    /// otherwise an org owed by a heavy one that left would hold off every
    /// org that arrives until it was paid. The bound is twice the total
    /// weight waiting: while the same orgs wait, credit seldom reaches it, so
    /// it does not change their order, and an org that keeps rejoining with
    /// one call, its debt forgotten each time, is still held to its share by
    /// what the others are owed.
    fn next(&mut self) -> Option<oneshot::Sender<()>> {
        for queue in &mut self.waiting {
            queue.calls.retain(|call| !call.is_closed());
        }
        self.waiting.retain(|queue| !queue.calls.is_empty());
        let total: i64 = self
            .waiting
            .iter()
            .map(|queue| i64::from(queue.weight))
            .sum();
        for queue in &mut self.waiting {
            queue.credit = queue.credit.clamp(-2 * total, 2 * total) + i64::from(queue.weight);
        }
        let (index, _) = self
            .waiting
            .iter()
            .enumerate()
            .max_by_key(|(index, queue)| (queue.credit, Reverse(*index)))?;
        let queue = &mut self.waiting[index];
        queue.credit -= total;
        let call = queue.calls.pop_front();
        if queue.calls.is_empty() {
            self.waiting.remove(index);
        }
        call
    }
}

/// The tenant whose share of the engine a request's calls wait in. Servers
/// always send one; without it, or with no weight, a call could never be
/// placed fairly.
pub(crate) fn tenant(
    tenant: Option<&worker::Tenant>,
) -> Result<&worker::Tenant, Report<WorkerError>> {
    match tenant {
        Some(tenant) if tenant.weight > 0 => Ok(tenant),
        Some(tenant) => {
            Err(Report::new(WorkerError::failed())
                .attach(format!("org {} has weight 0", tenant.org_id)))
        }
        None => Err(Report::new(WorkerError::failed()).attach("the request names no tenant")),
    }
}

#[cfg(all(test, not(shuttle)))]
mod tests {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use super::*;

    fn org(org: &str) -> worker::Tenant {
        worker::Tenant {
            org_id: org.to_owned(),
            weight: 1,
        }
    }

    fn poll<F: Future>(future: std::pin::Pin<&mut F>) -> Poll<F::Output> {
        future.poll(&mut Context::from_waker(Waker::noop()))
    }

    #[test]
    fn a_call_that_gives_up_never_keeps_a_place() {
        let gate = Arc::new(Gate::new(NonZeroUsize::MIN));
        let held = org("held");
        let Poll::Ready(place) = poll(pin!(gate.enter(Kind::Sample, &held))) else {
            panic!("a free place is taken at once");
        };
        let (alpha, beta) = (org("alpha"), org("beta"));
        // Boxed where the test drops them early.
        let mut early = Box::pin(gate.enter(Kind::Sample, &alpha));
        let mut waiting = pin!(gate.enter(Kind::Sample, &beta));
        assert!(poll(early.as_mut()).is_pending(), "the only place is held");
        assert!(
            poll(waiting.as_mut()).is_pending(),
            "the only place is held"
        );

        // Gives up before its place comes, so the place goes to the next call.
        drop(early);
        drop(place);
        let Poll::Ready(place) = poll(waiting.as_mut()) else {
            panic!("a call that gave up kept the place it was owed");
        };

        // Gives up after its place came, unpolled, so it passes the place on.
        let mut late = Box::pin(gate.enter(Kind::Sample, &alpha));
        assert!(poll(late.as_mut()).is_pending(), "the only place is held");
        drop(place);
        drop(late);
        let gamma = org("gamma");
        assert!(
            poll(pin!(gate.enter(Kind::Sample, &gamma))).is_ready(),
            "a call that gave up after its place came kept it"
        );
    }

    /// Queues `count` calls of `org` and returns their ends of the channel,
    /// which the caller keeps: a dropped one reads as a call that gave up.
    fn queue(
        state: &mut State, org: &str, weight: u32, count: usize,
    ) -> Vec<oneshot::Receiver<()>> {
        let tenant = worker::Tenant {
            org_id: org.to_owned(),
            weight,
        };
        (0..count)
            .map(|_| {
                let (sender, receiver) = oneshot::channel();
                state.push(&tenant, sender);
                receiver
            })
            .collect()
    }

    /// The org whose call `next` lets in.
    fn let_in(state: &mut State) -> OrgId {
        let waiting = |state: &State| -> Vec<(OrgId, usize)> {
            state
                .waiting
                .iter()
                .map(|queue| (queue.org.clone(), queue.calls.len()))
                .collect()
        };
        let before = waiting(state);
        state.next().expect("calls wait");
        let after = waiting(state);
        before
            .into_iter()
            .find(|queued| !after.contains(queued))
            .map(|(org, _)| org)
            .expect("one org's call went")
    }

    #[test]
    fn an_org_left_owed_by_a_heavy_one_does_not_hold_off_a_newcomer() {
        let mut state = State {
            free: 0,
            waiting: Vec::new(),
        };
        // Weight 100 against 1, so light is owed more with every place heavy
        // takes; with 50 calls heavy leaves when light is owed the most.
        let light = queue(&mut state, "light", 1, 100);
        let heavy = queue(&mut state, "heavy", 100, 50);
        while state.waiting.iter().any(|queue| queue.org.0 == "heavy") {
            let_in(&mut state);
        }
        // Light's credit is bounded by twice the weight still waiting, 4, so
        // the newcomer goes within four places; unbounded it would wait for 26.
        let new = queue(&mut state, "new", 1, 10);
        let order: Vec<OrgId> = (0..4).map(|_| let_in(&mut state)).collect();
        assert!(
            order.iter().any(|org| org.0 == "new"),
            "an org owed by one that left held off a newcomer: {order:?}"
        );
        drop((light, heavy, new));
    }
}

#[cfg(all(test, shuttle))]
mod shuttle_tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use metrl_proto::worker;

    use super::{Gate, Kind};

    fn tenant(org: &str, weight: u32) -> worker::Tenant {
        worker::Tenant {
            org_id: org.to_owned(),
            weight,
        }
    }

    // Catches place leaks when a waiting call is cancelled while another call
    // passes its place through the oneshot, over-admission past the gate limit,
    // and deadlocks that leave uncancelled waiters stranded.
    #[test]
    fn concurrent_enter_cancel_and_release_never_oversubscribe_or_leak_places() {
        let limit = NonZeroUsize::new(2).expect("2 is nonzero");
        shuttle::check_random(
            move || {
                shuttle::future::block_on(async move {
                    let gate = Arc::new(Gate::new(limit));
                    let inflight = Arc::new(AtomicUsize::new(0));
                    let mut handles = Vec::new();

                    // Three uncancelled calls across two orgs with different
                    // weights, using finish(Ok), finish(Err), and release().
                    for (index, who) in [
                        tenant("alpha", 3),
                        tenant("beta", 1),
                        tenant("alpha", 3),
                        tenant("beta", 1),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let gate = Arc::clone(&gate);
                        let inflight = Arc::clone(&inflight);
                        handles.push(shuttle::future::spawn(async move {
                            let place = gate.enter(Kind::Sample, &who).await;
                            let active = inflight.fetch_add(1, Ordering::SeqCst) + 1;
                            assert!(
                                active <= limit.get(),
                                "gate admitted {active} callers above limit {}",
                                limit.get()
                            );
                            shuttle::future::yield_now().await;
                            inflight.fetch_sub(1, Ordering::SeqCst);
                            match index % 3 {
                                0 => drop(place.finish::<(), ()>(Ok(()))),
                                1 => drop(place.finish::<(), ()>(Err(()))),
                                _ => place.release(),
                            }
                        }));
                    }

                    // Two waiters aborted at arbitrary scheduling points so
                    // Waiting::drop races with Gate::pass sending on oneshot.
                    let mut cancelled = Vec::new();
                    for who in [tenant("alpha", 3), tenant("gamma", 2)] {
                        let gate = Arc::clone(&gate);
                        let inflight = Arc::clone(&inflight);
                        let task = shuttle::future::spawn(async move {
                            let place = gate.enter(Kind::Train, &who).await;
                            let active = inflight.fetch_add(1, Ordering::SeqCst) + 1;
                            assert!(
                                active <= limit.get(),
                                "gate admitted {active} callers above limit {}",
                                limit.get()
                            );
                            inflight.fetch_sub(1, Ordering::SeqCst);
                            place.release();
                        });
                        let abort = task.abort_handle();
                        let aborter = shuttle::future::spawn(async move {
                            abort.abort();
                        });
                        cancelled.push((task, aborter));
                    }

                    for handle in handles {
                        handle.await.expect("uncancelled gate caller must complete");
                    }
                    for (task, aborter) in cancelled {
                        drop(task.await);
                        aborter.await.expect("aborter must complete");
                    }

                    let state = gate.state.lock();
                    assert_eq!(
                        state.free,
                        limit.get(),
                        "every gate place must return once all callers finish"
                    );
                    assert!(
                        state.waiting.is_empty(),
                        "no waiting queue may remain once all callers finish"
                    );
                    drop(state);
                });
            },
            500,
        );
    }
}
