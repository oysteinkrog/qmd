# Database Migration Rollout — Q3 Roadmap

Notes on planning and executing the long-postponed database migration for
the main product, since it kept getting pushed back in favor of feature work
and finally became urgent enough to prioritize this quarter.

## Background

The system had been running on the original database engine since the very
first version of the product, back when the data volume and access patterns
were nothing like what they are today. Over the years the team had bolted on
increasingly elaborate workarounds — read replicas, caching layers, manual
sharding for the largest customers — to keep performance acceptable, but
each of those workarounds added operational complexity and made the system
harder to reason about. The engineering team had been flagging for over a
year that a proper migration to a more suitable engine would eventually be
unavoidable, but it kept losing out to shorter-term feature priorities in
planning discussions.

What finally forced the issue was a string of incidents during the busiest
week of the quarter, where the caching layer workarounds actually made an
underlying data consistency bug worse rather than papering over it, and a
subset of customers saw stale data for several hours before anyone caught
it. That incident review concluded, in no uncertain terms, that the
workarounds had reached the point of diminishing returns and that the
migration needed to be scheduled for real rather than discussed indefinitely.

Planning the actual migration took the better part of two months. The team
had to design a dual-write strategy so that both the old and new databases
stayed in sync during the transition window, build extensive verification
tooling to compare row counts and checksums between the two systems
continuously, and rehearse the cutover procedure twice against a full
production-sized copy of the data before attempting it for real. There was
also a fair amount of debate about whether to do the cutover in one shot or
stage it customer-by-customer, eventually landing on a staged rollout
starting with internal test accounts, then a handful of small customers who
had agreed to be early adopters, and finally the rest of the customer base
once the staged batches showed no issues.

Communication with customers was another workstream running in parallel to
the technical planning. Legal and support needed enough lead time to draft
a notice explaining that a brief maintenance window might be needed for the
largest accounts during the final cutover, without going into internal
detail about the caching-layer incident that had prompted the whole project
in the first place. Support also asked for a runbook of likely symptoms if
anything did go wrong post-cutover, so that front-line staff wouldn't be
caught flat-footed fielding tickets about a system change they hadn't been
closely involved in planning.

On the infrastructure side, provisioning the new database cluster with
enough headroom for the largest customers' data volumes took longer than
expected, partly because the cloud provider's default quotas for the
instance types under consideration required a support ticket and a few days
of back-and-forth to raise. That turned into one of the more mundane but
real risks to the migration timeline — not the software work itself, but
simply waiting on a quota increase from a third party.

The rehearsal cutovers against the production-sized copy surfaced a handful
of smaller issues worth fixing before the real thing: a background job that
assumed the old database's specific locking behavior and needed rewriting,
a monitoring dashboard that pointed at the old connection string and would
have gone dark silently during the real cutover if left unfixed, and a
handful of slow queries that performed fine on the old engine's query
planner but needed new indexes to perform acceptably on the new one.
Finding those during a rehearsal rather than during the real cutover was
exactly the point of doing two full rehearsals rather than one.

## Where things stand

The migration finished over the weekend without incident, and the team has
been monitoring closely since then for any regressions in either
performance or correctness. So far the dashboards look clean — no error
rate spike, no unexpected latency increase, and the verification tooling
hasn't flagged a single row mismatch across the full customer base.

## Next steps

Keep the old database running in read-only mode for another two weeks as a
safety net before decommissioning it entirely, and write up the whole
process as an internal case study since several other teams have similar
migrations of their own coming up.
