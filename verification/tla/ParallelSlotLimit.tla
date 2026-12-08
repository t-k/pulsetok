-------------------------- MODULE ParallelSlotLimit --------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS CpuCounts, ThreadRequests, MaxWorkers
VARIABLES cpu, request, slots, finished
vars == <<cpu, request, slots, finished>>

Min(a, b) == IF a <= b THEN a ELSE b
Limit(c, r) == Min(MaxWorkers, IF r = 0 THEN c ELSE r)

Init ==
  /\ cpu \in CpuCounts
  /\ request \in ThreadRequests
  /\ slots \in 1..Limit(cpu, request)
  /\ finished = {}

Complete ==
  \E slot \in (1..slots) \ finished:
    /\ finished' = finished \cup {slot}
    /\ UNCHANGED <<cpu, request, slots>>

Next == Complete \/ (finished = 1..slots /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Complete)

Bounded ==
  /\ request = 0 => slots <= cpu
  /\ slots <= MaxWorkers
  /\ request > 0 => slots <= request
  /\ finished \subseteq 1..slots

EventuallyFinished == <>(finished = 1..slots)
=============================================================================
