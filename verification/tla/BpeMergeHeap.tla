--------------------------- MODULE BpeMergeHeap ---------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT MaxLen, Ranks, NoneRank

ASSUME MaxLen >= 3 /\ NoneRank \notin Ranks

Positions == 1..MaxLen
Sentinel == MaxLen + 1

(* All multi-byte spans [a, b) with 1 <= a, a + 2 <= b <= MaxLen + 1 *)
MergeSpans == { <<a, b>> \in Positions \X (2..Sentinel) : a + 2 <= b }

AllRanks == Ranks \cup {NoneRank}

VARIABLES
  rankMap,    \* Function from MergeSpans -> AllRanks
  alive,      \* [Positions -> BOOLEAN] (parallel state for heap BPE)
  nextIdx,    \* [Positions -> 2..Sentinel] (exclusive end of token starting at i)
  prevIdx,    \* [Positions -> 0..MaxLen] (0 means head)
  heap,       \* Set of queued entries [rank |-> r, left |-> i, right |-> j, rightEnd |-> k]
  pushes,     \* Total heap pushes ever performed (proves <= 3 * MaxLen - 3 capacity bound)
  linAlive,   \* Shadow reference state updated by pure O(N^2) linear argmin scan
  linNext     \* Shadow reference exclusive end map

vars == <<rankMap, alive, nextIdx, prevIdx, heap, pushes, linAlive, linNext>>

PairRank(rm, nxt, i) ==
  IF nxt[i] = Sentinel THEN NoneRank
  ELSE rm[<<i, nxt[nxt[i]]>>]

EntryValid(e) ==
  /\ alive[e.left]
  /\ nextIdx[e.left] = e.right
  /\ e.right < Sentinel
  /\ alive[e.right]
  /\ nextIdx[e.right] = e.rightEnd

LexLessEq(e1, e2) ==
  \/ e1.rank < e2.rank
  \/ (e1.rank = e2.rank /\ e1.left < e2.left)
  \/ (e1.rank = e2.rank /\ e1.left = e2.left /\ e1.right < e2.right)
  \/ (e1.rank = e2.rank /\ e1.left = e2.left /\ e1.right = e2.right /\ e1.rightEnd <= e2.rightEnd)

ValidHeapEntries == { e \in heap : EntryValid(e) }

MinHeapEntry(S) ==
  CHOOSE e \in S : \A o \in S : LexLessEq(e, o)

(* Pure O(N^2) linear scan over currently active adjacent pairs *)
LinearCandidates ==
  { i \in Positions :
      /\ linAlive[i]
      /\ linNext[i] < Sentinel
      /\ PairRank(rankMap, linNext, i) /= NoneRank }

LinearBestLeft ==
  CHOOSE i \in LinearCandidates :
    \A k \in LinearCandidates :
      LET ri == PairRank(rankMap, linNext, i)
          rk == PairRank(rankMap, linNext, k)
      IN ri < rk \/ (ri = rk /\ i <= k)

Init ==
  /\ rankMap \in [MergeSpans -> AllRanks]
  /\ alive = [i \in Positions |-> TRUE]
  /\ nextIdx = [i \in Positions |-> i + 1]
  /\ prevIdx = [i \in Positions |-> i - 1]
  /\ LET initEntries == { [rank |-> rankMap[<<i, i + 2>>], left |-> i, right |-> i + 1, rightEnd |-> i + 2] :
                          i \in { k \in 1..(MaxLen - 1) : rankMap[<<k, k + 2>>] /= NoneRank } }
     IN /\ heap = initEntries
        /\ pushes = Cardinality(initEntries)
  /\ linAlive = [i \in Positions |-> TRUE]
  /\ linNext = [i \in Positions |-> i + 1]

(* Step 1: Pop and discard a stale entry at the top of the min-heap (lazy deletion) *)
DiscardStaleTop ==
  /\ heap /= {}
  /\ LET top == MinHeapEntry(heap) IN
       /\ ~EntryValid(top)
       /\ heap' = heap \ {top}
       /\ UNCHANGED <<rankMap, alive, nextIdx, prevIdx, pushes, linAlive, linNext>>

(* Step 2: Pop a valid min-heap entry, merge (i, j) -> i, push updated neighbor pairs,
   and simultaneously step the O(N^2) linear reference model *)
MergeValidTop ==
  /\ heap /= {}
  /\ LET top == MinHeapEntry(heap)
         i == top.left
         j == top.right
         afterJ == nextIdx[j]
         p == prevIdx[i]
     IN
       /\ EntryValid(top)
       /\ LinearCandidates /= {}
       /\ alive' = [alive EXCEPT ![j] = FALSE]
       /\ nextIdx' = [nextIdx EXCEPT ![i] = afterJ]
       /\ prevIdx' = IF afterJ < Sentinel
                     THEN [prevIdx EXCEPT ![afterJ] = i]
                     ELSE prevIdx
       /\ LET rem == heap \ {top}
              addLeft ==
                IF p >= 1 /\ rankMap[<<p, afterJ>>] /= NoneRank
                THEN { [rank |-> rankMap[<<p, afterJ>>], left |-> p, right |-> i, rightEnd |-> afterJ] }
                ELSE {}
              addRight ==
                IF afterJ < Sentinel /\ rankMap[<<i, nextIdx[afterJ]>>] /= NoneRank
                THEN { [rank |-> rankMap[<<i, nextIdx[afterJ]>>], left |-> i, right |-> afterJ, rightEnd |-> nextIdx[afterJ]] }
                ELSE {}
          IN /\ heap' = rem \cup addLeft \cup addRight
             /\ pushes' = pushes + Cardinality(addLeft) + Cardinality(addRight)
       /\ LET li == LinearBestLeft
              lj == linNext[li]
          IN /\ linAlive' = [linAlive EXCEPT ![lj] = FALSE]
             /\ linNext' = [linNext EXCEPT ![li] = linNext[lj]]
       /\ UNCHANGED rankMap

(* Explicit stuttering termination when heap is drained *)
Terminated ==
  /\ heap = {}
  /\ LinearCandidates = {}
  /\ UNCHANGED vars

Next ==
  \/ DiscardStaleTop
  \/ MergeValidTop
  \/ Terminated

(* --- Safety & Exact Equivalence Invariants --- *)

TypeOK ==
  /\ alive \in [Positions -> BOOLEAN]
  /\ nextIdx \in [Positions -> 2..Sentinel]
  /\ prevIdx \in [Positions -> 0..MaxLen]

(* Doubly-linked list & contiguous partition invariants *)
PartitionInvariant ==
  /\ alive[1]
  /\ prevIdx[1] = 0
  /\ \A i \in Positions :
       alive[i] =>
         /\ nextIdx[i] > i
         /\ nextIdx[i] <= Sentinel
         /\ (\A m \in Positions : (i < m /\ m < nextIdx[i]) => ~alive[m])
         /\ (nextIdx[i] < Sentinel => (alive[nextIdx[i]] /\ prevIdx[nextIdx[i]] = i))
         /\ (prevIdx[i] >= 1 => (alive[prevIdx[i]] /\ nextIdx[prevIdx[i]] = i))

(* Every valid heap entry carries the exact current merge rank of (left, next[left]) *)
HeapRankConsistent ==
  \A e \in ValidHeapEntries :
    /\ e.right < Sentinel
    /\ alive[e.right]
    /\ e.rank = PairRank(rankMap, nextIdx, e.left)
    /\ e.rank /= NoneRank

(* Completeness: every active mergeable adjacent pair is represented in the heap *)
HeapComplete ==
  \A i \in Positions :
    (alive[i] /\ nextIdx[i] < Sentinel /\ PairRank(rankMap, nextIdx, i) /= NoneRank) =>
      [rank |-> PairRank(rankMap, nextIdx, i), left |-> i, right |-> nextIdx[i], rightEnd |-> nextIdx[nextIdx[i]]] \in heap

(* Lockstep equivalence: lazy-deletion min-heap BPE produces the EXACT same merges as O(N^2) linear scan *)
MatchesLinearGreedy ==
  /\ alive = linAlive
  /\ nextIdx = linNext
  /\ pushes <= 3 * MaxLen - 3
  /\ Cardinality(heap) <= 3 * MaxLen - 3

=============================================================================
