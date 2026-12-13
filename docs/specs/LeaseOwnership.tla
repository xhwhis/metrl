---- MODULE LeaseOwnership ----
EXTENDS Naturals, FiniteSets

\* ADR 0004: lease renewal, rendezvous placement, handoff, self-fencing,
\* graceful release, and delayed in-flight renewals/writes.
\*
\* Source mapping:
\*   crates/meta/sql/renew_leases.sql     -> RenewOk, RenewSentButTimedOut, DelayedRenewLands
\*   crates/meta/sql/release_leases.sql   -> GracefulShutdown
\*   crates/server/src/model/lease.rs     -> SelfFence, RenewOk (reconcile)
\*   crates/server/src/peer.rs            -> ExpireServerRow

CONSTANTS
    Servers,          \* {1, 2, 3}, smaller id = higher rendezvous hash rank
    MaxGen,           \* upper bound on models.generation
    CheckFenceFlag,   \* TRUE: real `AND NOT $3::boolean`; FALSE: mutation test
    UseFreeLong       \* TRUE: real `<= now() - TTL` fallback; FALSE: mutation test

ASSUME Servers \subseteq Nat /\ Servers /= {}
ASSUME MaxGen \in Nat /\ MaxGen >= 2
ASSUME CheckFenceFlag \in BOOLEAN /\ UseFreeLong \in BOOLEAN

None == 0
TopRanked(S) == CHOOSE s \in S : \A t \in S : s <= t

VARIABLES
    dbServerRow,      \* [Servers -> BOOLEAN]: servers.alive_until > now()
    dbOwner,          \* Servers \cup {0}: models.owner_server
    dbLeaseValid,     \* BOOLEAN: models.lease_until > now()
    dbFreeLong,       \* BOOLEAN: coalesce(lease_until, created_at) <= now() - TTL
    dbGen,            \* 0..MaxGen: models.generation
    dbHandoff,        \* Servers \cup {0}: models.handoff_to
    sUp,              \* [Servers -> BOOLEAN]: server process alive
    sViewFresh,       \* [Servers -> BOOLEAN]: view.ensure_fresh()
    sRenewed,         \* [Servers -> BOOLEAN]: renewed.is_some() in own_models
    sFenced,          \* [Servers -> BOOLEAN]: fenced flag in own_models
    sActorGen,        \* [Servers -> 0..MaxGen]: running actor generation (0 = none)
    inFlightRenew,    \* delayed timed-out renew_leases queries still queued to Postgres
    inFlightWrite,    \* delayed generation-fenced writes from running/stopped actors
    stoppedGens,      \* generations whose actor was stopped by fence/reconcile/shutdown
    reusedStoppedGen, \* ghost: TRUE if a stopped generation was ever spawned again
    staleWriteLanded  \* ghost: TRUE if a write from a stopped gen landed while >= gen runs

vars == <<
    dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
    sUp, sViewFresh, sRenewed, sFenced, sActorGen,
    inFlightRenew, inFlightWrite,
    stoppedGens, reusedStoppedGen, staleWriteLanded
>>

TypeOK ==
    /\ dbServerRow \in [Servers -> BOOLEAN]
    /\ dbOwner \in Servers \cup {None}
    /\ dbLeaseValid \in BOOLEAN
    /\ dbFreeLong \in BOOLEAN
    /\ (~dbLeaseValid \/ ~dbFreeLong)
    /\ dbGen \in 0..MaxGen
    /\ dbHandoff \in Servers \cup {None}
    /\ sUp \in [Servers -> BOOLEAN]
    /\ sViewFresh \in [Servers -> BOOLEAN]
    /\ sRenewed \in [Servers -> BOOLEAN]
    /\ sFenced \in [Servers -> BOOLEAN]
    /\ sActorGen \in [Servers -> 0..MaxGen]
    /\ inFlightRenew \subseteq [server : Servers, fenced : BOOLEAN]
    /\ inFlightWrite \subseteq [server : Servers, gen : 1..MaxGen]
    /\ stoppedGens \subseteq 1..MaxGen
    /\ reusedStoppedGen \in BOOLEAN
    /\ staleWriteLanded \in BOOLEAN

InFlightBound ==
    Cardinality(inFlightRenew) + Cardinality(inFlightWrite) <= 2

\* Exact WHERE and SET helpers from crates/meta/sql/renew_leases.sql.
LiveServers == {s \in Servers : dbServerRow[s]}
RankedPool(s) == {t \in LiveServers : t /= dbOwner \/ t = s}

CanAcquire(s) ==
    \/ (dbOwner = s /\ dbLeaseValid)
    \/ dbHandoff = s
    \/ /\ (dbOwner = None \/ ~dbLeaseValid)
       /\ \/ (UseFreeLong /\ dbFreeLong)
          \/ (RankedPool(s) /= {} /\ s = TopRanked(RankedPool(s)))

NextGen(s, fencedFlag) ==
    IF dbOwner = s /\ dbLeaseValid /\ (~CheckFenceFlag \/ ~fencedFlag)
    THEN dbGen
    ELSE dbGen + 1

NextHandoff(s) ==
    IF LiveServers = {} THEN None
    ELSE LET top == TopRanked(LiveServers)
         IN IF top = s THEN None ELSE top

Init ==
    /\ dbServerRow = [s \in Servers |-> TRUE]
    /\ dbOwner = None
    /\ dbLeaseValid = FALSE
    /\ dbFreeLong = FALSE
    /\ dbGen = 0
    /\ dbHandoff = None
    /\ sUp = [s \in Servers |-> TRUE]
    /\ sViewFresh = [s \in Servers |-> TRUE]
    /\ sRenewed = [s \in Servers |-> FALSE]
    /\ sFenced = [s \in Servers |-> FALSE]
    /\ sActorGen = [s \in Servers |-> 0]
    /\ inFlightRenew = {}
    /\ inFlightWrite = {}
    /\ stoppedGens = {}
    /\ reusedStoppedGen = FALSE
    /\ staleWriteLanded = FALSE

\* renew_leases.sql + reconcile() in crates/server/src/model/lease.rs.
RenewOk(s) ==
    /\ sUp[s]
    /\ sViewFresh[s]
    /\ LET acquired == CanAcquire(s)
           newGen == IF acquired THEN NextGen(s, sFenced[s]) ELSE dbGen
       IN
       /\ newGen <= MaxGen
       /\ IF acquired THEN
             /\ dbOwner' = s
             /\ dbLeaseValid' = TRUE
             /\ dbFreeLong' = FALSE
             /\ dbGen' = newGen
             /\ dbHandoff' = NextHandoff(s)
          ELSE
             UNCHANGED <<dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff>>
       /\ sRenewed' = [sRenewed EXCEPT ![s] = TRUE]
       /\ sFenced' = [sFenced EXCEPT ![s] = FALSE]
       /\ IF acquired THEN
             IF sActorGen[s] = newGen THEN
                UNCHANGED <<sActorGen, stoppedGens, reusedStoppedGen>>
             ELSE
                /\ sActorGen' = [sActorGen EXCEPT ![s] = newGen]
                /\ stoppedGens' = IF sActorGen[s] > 0 THEN stoppedGens \cup {sActorGen[s]} ELSE stoppedGens
                /\ reusedStoppedGen' = (reusedStoppedGen \/ (newGen \in stoppedGens'))
          ELSE
             /\ sActorGen' = [sActorGen EXCEPT ![s] = 0]
             /\ stoppedGens' = IF sActorGen[s] > 0 THEN stoppedGens \cup {sActorGen[s]} ELSE stoppedGens
             /\ UNCHANGED reusedStoppedGen
    /\ UNCHANGED <<dbServerRow, sUp, sViewFresh, inFlightRenew, inFlightWrite, staleWriteLanded>>

\* Client hits RENEW_TIMEOUT (2s) or fence(renewed) cancels the future while SQL stays queued.
RenewSentButTimedOut(s) ==
    /\ sUp[s]
    /\ sViewFresh[s]
    /\ inFlightRenew' = inFlightRenew \cup {[server |-> s, fenced |-> sFenced[s]]}
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightWrite, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

DelayedRenewLands(msg) ==
    /\ msg \in inFlightRenew
    /\ LET s == msg.server
           acquired == CanAcquire(s)
           newGen == IF acquired THEN NextGen(s, msg.fenced) ELSE dbGen
       IN
       /\ newGen <= MaxGen
       /\ inFlightRenew' = inFlightRenew \ {msg}
       /\ IF acquired THEN
             /\ dbOwner' = s
             /\ dbLeaseValid' = TRUE
             /\ dbFreeLong' = FALSE
             /\ dbGen' = newGen
             /\ dbHandoff' = NextHandoff(s)
          ELSE
             UNCHANGED <<dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff>>
    /\ UNCHANGED <<
           dbServerRow, sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightWrite, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

\* fence(renewed) fires after FENCE_AFTER (7s): stop_all(), renewed = None, fenced = true.
SelfFence(s) ==
    /\ sUp[s]
    /\ sRenewed[s]
    /\ sRenewed' = [sRenewed EXCEPT ![s] = FALSE]
    /\ sFenced' = [sFenced EXCEPT ![s] = TRUE]
    /\ sActorGen' = [sActorGen EXCEPT ![s] = 0]
    /\ stoppedGens' = IF sActorGen[s] > 0 THEN stoppedGens \cup {sActorGen[s]} ELSE stoppedGens
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sUp, sViewFresh, inFlightRenew, inFlightWrite, reusedStoppedGen, staleWriteLanded
       >>

EmitWrite(s) ==
    /\ sUp[s]
    /\ sActorGen[s] > 0
    /\ inFlightWrite' = inFlightWrite \cup {[server |-> s, gen |-> sActorGen[s]]}
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightRenew, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

DeliverWrite(msg) ==
    /\ msg \in inFlightWrite
    /\ inFlightWrite' = inFlightWrite \ {msg}
    /\ IF msg.gen = dbGen THEN
          LET newerOrSameRunning == \E s \in Servers : sActorGen[s] >= msg.gen
              fromStopped == msg.gen \in stoppedGens
              otherRunning == \E s \in Servers : s /= msg.server /\ sActorGen[s] = dbGen
          IN staleWriteLanded' = (staleWriteLanded \/ (fromStopped /\ newerOrSameRunning) \/ otherRunning)
       ELSE
          UNCHANGED staleWriteLanded
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightRenew, stoppedGens, reusedStoppedGen
       >>

ExpireLease ==
    /\ dbLeaseValid
    /\ dbLeaseValid' = FALSE
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbFreeLong, dbGen, dbHandoff,
           sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightRenew, inFlightWrite, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

BecomeFreeLong ==
    /\ ~dbLeaseValid
    /\ ~dbFreeLong
    /\ dbFreeLong' = TRUE
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbGen, dbHandoff,
           sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightRenew, inFlightWrite, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

GracefulShutdown(s) ==
    /\ sUp[s]
    /\ sUp' = [sUp EXCEPT ![s] = FALSE]
    /\ sRenewed' = [sRenewed EXCEPT ![s] = FALSE]
    /\ sFenced' = [sFenced EXCEPT ![s] = FALSE]
    /\ sActorGen' = [sActorGen EXCEPT ![s] = 0]
    /\ stoppedGens' = IF sActorGen[s] > 0 THEN stoppedGens \cup {sActorGen[s]} ELSE stoppedGens
    /\ IF dbOwner = s /\ dbLeaseValid THEN
          dbLeaseValid' = FALSE
       ELSE
          UNCHANGED dbLeaseValid
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbFreeLong, dbGen, dbHandoff,
           sViewFresh, inFlightRenew, inFlightWrite, reusedStoppedGen, staleWriteLanded
       >>

Crash(s) ==
    /\ sUp[s]
    /\ sUp' = [sUp EXCEPT ![s] = FALSE]
    /\ sRenewed' = [sRenewed EXCEPT ![s] = FALSE]
    /\ sFenced' = [sFenced EXCEPT ![s] = FALSE]
    /\ sActorGen' = [sActorGen EXCEPT ![s] = 0]
    /\ stoppedGens' = IF sActorGen[s] > 0 THEN stoppedGens \cup {sActorGen[s]} ELSE stoppedGens
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sViewFresh, inFlightRenew, inFlightWrite, reusedStoppedGen, staleWriteLanded
       >>

ExpireServerRow(s) ==
    /\ dbServerRow[s]
    /\ ~sUp[s]
    /\ dbServerRow' = [dbServerRow EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sUp, sViewFresh, sRenewed, sFenced, sActorGen,
           inFlightRenew, inFlightWrite, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

ToggleViewFresh(s) ==
    /\ sUp[s]
    /\ sViewFresh' = [sViewFresh EXCEPT ![s] = ~sViewFresh[s]]
    /\ UNCHANGED <<
           dbServerRow, dbOwner, dbLeaseValid, dbFreeLong, dbGen, dbHandoff,
           sUp, sRenewed, sFenced, sActorGen,
           inFlightRenew, inFlightWrite, stoppedGens, reusedStoppedGen, staleWriteLanded
       >>

Next ==
    \/ \E s \in Servers :
        \/ RenewOk(s)
        \/ RenewSentButTimedOut(s)
        \/ SelfFence(s)
        \/ EmitWrite(s)
        \/ GracefulShutdown(s)
        \/ Crash(s)
        \/ ExpireServerRow(s)
        \/ ToggleViewFresh(s)
    \/ \E msg \in inFlightRenew : DelayedRenewLands(msg)
    \/ \E msg \in inFlightWrite : DeliverWrite(msg)
    \/ ExpireLease
    \/ BecomeFreeLong

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

UniqueCurrentGenActor ==
    \A s1, s2 \in Servers :
        (sActorGen[s1] = dbGen /\ sActorGen[s2] = dbGen /\ dbGen > 0) => s1 = s2

UniqueGenAcrossActors ==
    \A s1, s2 \in Servers :
        (sActorGen[s1] > 0 /\ sActorGen[s1] = sActorGen[s2]) => s1 = s2

ActorGenBounded ==
    \A s \in Servers : sActorGen[s] <= dbGen

NoReusedStoppedGen == ~reusedStoppedGen
NoStaleWrite == ~staleWriteLanded

CurrentActorMatchesOwner ==
    \A s \in Servers : (dbGen > 0 /\ sActorGen[s] = dbGen) => dbOwner = s

\* ==================== LIVENESS SCENARIOS ====================

\* Top-ranked server 1 has a stale CDC view (peer::stay keeps dbServerRow[1] = TRUE,
\* own_models never renews) or crashed with a live row; servers 2 and 3 are healthy.
InitStaleTop ==
    /\ dbServerRow = [s \in Servers |-> TRUE]
    /\ dbOwner \in {None, 1, 2, 3}
    /\ dbLeaseValid \in IF dbOwner = None THEN {FALSE} ELSE BOOLEAN
    /\ dbFreeLong = FALSE
    /\ dbGen = IF dbOwner = None THEN 0 ELSE 1
    /\ dbHandoff \in {None, 1, 2, 3}
    /\ sUp = [s \in Servers |-> s /= 1]
    /\ sViewFresh = [s \in Servers |-> s /= 1]
    /\ sRenewed = [s \in Servers |-> FALSE]
    /\ sFenced = [s \in Servers |-> FALSE]
    /\ sActorGen = [s \in Servers |-> IF s = dbOwner /\ dbLeaseValid /\ s /= 1 THEN 1 ELSE 0]
    /\ inFlightRenew = {}
    /\ inFlightWrite = {}
    /\ stoppedGens = {}
    /\ reusedStoppedGen = FALSE
    /\ staleWriteLanded = FALSE

\* Top-ranked server 1 joined while server 2 or 3 owns the model.
InitJoinTop ==
    /\ dbServerRow = [s \in Servers |-> TRUE]
    /\ dbOwner \in {2, 3}
    /\ dbLeaseValid = TRUE
    /\ dbFreeLong = FALSE
    /\ dbGen = 1
    /\ dbHandoff = None
    /\ sUp = [s \in Servers |-> TRUE]
    /\ sViewFresh = [s \in Servers |-> TRUE]
    /\ sRenewed = [s \in Servers |-> FALSE]
    /\ sFenced = [s \in Servers |-> FALSE]
    /\ sActorGen = [s \in Servers |-> IF s = dbOwner THEN 1 ELSE 0]
    /\ inFlightRenew = {}
    /\ inFlightWrite = {}
    /\ stoppedGens = {}
    /\ reusedStoppedGen = FALSE
    /\ staleWriteLanded = FALSE

ExpireDeadOwnersLease ==
    /\ dbLeaseValid
    /\ dbOwner /= None
    /\ ~(sUp[dbOwner] /\ sViewFresh[dbOwner])
    /\ ExpireLease

NextLive ==
    \/ \E s \in Servers : RenewOk(s)
    \/ ExpireDeadOwnersLease
    \/ BecomeFreeLong

FairnessLive ==
    /\ \A s \in Servers : WF_vars(RenewOk(s))
    /\ WF_vars(ExpireDeadOwnersLease)
    /\ WF_vars(BecomeFreeLong)

SpecStaleTop == InitStaleTop /\ [][NextLive]_vars /\ FairnessLive
SpecJoinTop  == InitJoinTop  /\ [][NextLive]_vars /\ FairnessLive

EventuallyHealthyOwner ==
    <>[](\E s \in {2, 3} : dbOwner = s /\ dbLeaseValid /\ sActorGen[s] = dbGen /\ dbGen > 0)

EventuallyMovesToTop ==
    <>(dbOwner = 1 /\ dbLeaseValid /\ sActorGen[1] = dbGen /\ dbHandoff = None)

====
