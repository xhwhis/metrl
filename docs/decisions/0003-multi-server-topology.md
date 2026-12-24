# 0003. Multi-server topology

## Context

Metrl must scale out behind a load balancer: any server may receive any request, and
workers must keep serving when a server dies.

## Decision

- Servers are peers with no leader. Each one accepts every API request.
- A worker registers with any server; registration lands in Postgres and reaches every
  server through CDC, and every server dials the worker.
- Training requests are routed through Postgres to the owner of the model, the live
  server the model ranks first for (0004).
- Server-to-server RPCs (`PeerService`) handle only in-memory sampling state:
  `GetSampleResult` fetches results from the server that ran the sample, `CancelSample`
  cancels in-flight work on that holder, and `NotifySample`, `RetrieveFutures`,
  `ListTargetSamples`, and `DropSamples` coordinate `retrieve_futures` completion queues
  and RF-3 failover across peer servers. A sample's request id carries its holder
  server's tag, and `servers` maps live tags to peer addresses, so any server knows whom
  to ask from its view; a tag the view lacks, from a holder that joined after the view
  last caught up or one whose row is gone, costs a lookup in Postgres. If that server is
  gone the answer is 410: its row lapsed, or its address refuses connections or is
  answered by a process that did not issue the id.

## Alternatives

- Pinning workers to one server: a server failure strands its workers.
- General request forwarding between servers: more coupling and failure modes.
- Sample results in the object store: removes the peer RPC but adds a write and read
  per sample.
- HTTP redirects to the owner: exposes internal addresses and depends on SDK behavior.
- A shared index from sample id to server: one write per sample, when the id itself can
  name the server.
- Dynamo-style soft-state events between peers: Metrl already has an authoritative,
  ordered change stream in CDC.

## Consequences

Adding a server needs no coordination. Each worker accepts connections from every
server, so connection count grows as servers × workers.
