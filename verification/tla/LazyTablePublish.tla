-------------------------- MODULE LazyTablePublish --------------------------
(* Lazy publication of the backtracking BPE tables (`ptok_vocab_get_bt_tables` in native/src/ptok_bpe.c).

   A thread loads the vocabulary's pointer (acquire). When it is NULL, the thread builds its own tables (or
   fails, which yields the sentinel UNAVAILABLE), then tries a compare-and-swap from NULL. The winner uses its
   own tables; a loser frees what it built and uses the value it found. Tables are freed once more, when the
   vocabulary is freed after every thread has finished; freeing the sentinel is a no-op.

   `LoserKeeps` = TRUE models the bug where a loser keeps using its own (unpublished) tables instead of the
   published ones; `LoserFreesPublished` = TRUE models freeing the value found instead of the one built. TLC
   must report a violation for each. *)
EXTENDS Naturals, FiniteSets

CONSTANTS Threads, MaxBuilds, LoserKeeps, LoserFreesPublished

(* Pointer values: NULL, the tables of the n-th build (1..MaxBuilds), and the sentinel. *)
Null == 0
Unavailable == MaxBuilds + 1

VARIABLES published, pc, cur, mine, built, freed, doubleFree, vocabFreed, calls
vars == <<published, pc, cur, mine, built, freed, doubleFree, vocabFreed, calls>>

Objects == 1..MaxBuilds

Init ==
  /\ published = Null
  /\ pc = [t \in Threads |-> "idle"]
  /\ cur = [t \in Threads |-> Null]
  /\ mine = [t \in Threads |-> Null]
  /\ built = 0
  /\ freed = {}
  /\ doubleFree = FALSE
  /\ vocabFreed = FALSE
  /\ calls = [t \in Threads |-> 0]

Free(x) ==
  IF x \in Objects
    THEN /\ doubleFree' = (doubleFree \/ x \in freed)
         /\ freed' = freed \cup {x}
    ELSE UNCHANGED <<doubleFree, freed>>

(* One call per step at most twice per thread, to bound the state space. *)
Start(t) ==
  /\ pc[t] = "idle"
  /\ calls[t] < 2
  /\ ~vocabFreed
  /\ calls' = [calls EXCEPT ![t] = @ + 1]
  /\ IF published = Null
       THEN /\ pc' = [pc EXCEPT ![t] = "build"]
            /\ cur' = cur
       ELSE /\ pc' = [pc EXCEPT ![t] = "use"]
            /\ cur' = [cur EXCEPT ![t] = published]
  /\ UNCHANGED <<published, mine, built, freed, doubleFree, vocabFreed>>

Build(t) ==
  /\ pc[t] = "build"
  /\ \/ /\ built < MaxBuilds
        /\ built' = built + 1
        /\ mine' = [mine EXCEPT ![t] = built + 1]
     \/ /\ mine' = [mine EXCEPT ![t] = Unavailable]
        /\ built' = built
  /\ pc' = [pc EXCEPT ![t] = "cas"]
  /\ UNCHANGED <<published, cur, freed, doubleFree, vocabFreed, calls>>

Cas(t) ==
  /\ pc[t] = "cas"
  /\ IF published = Null
       THEN /\ published' = mine[t]
            /\ cur' = [cur EXCEPT ![t] = mine[t]]
            /\ UNCHANGED <<freed, doubleFree>>
       ELSE /\ published' = published
            /\ cur' = [cur EXCEPT ![t] = IF LoserKeeps THEN mine[t] ELSE published]
            /\ IF LoserKeeps THEN UNCHANGED <<freed, doubleFree>>
               ELSE Free(IF LoserFreesPublished THEN published ELSE mine[t])
  /\ pc' = [pc EXCEPT ![t] = "use"]
  /\ mine' = [mine EXCEPT ![t] = Null]
  /\ UNCHANGED <<built, vocabFreed, calls>>

Finish(t) ==
  /\ pc[t] = "use"
  /\ pc' = [pc EXCEPT ![t] = "idle"]
  /\ cur' = [cur EXCEPT ![t] = Null]
  /\ UNCHANGED <<published, mine, built, freed, doubleFree, vocabFreed, calls>>

FreeVocab ==
  /\ ~vocabFreed
  /\ \A t \in Threads : pc[t] = "idle"
  /\ vocabFreed' = TRUE
  /\ Free(published)
  /\ UNCHANGED <<published, pc, cur, mine, built, calls>>

Next ==
  \/ \E t \in Threads : Start(t) \/ Build(t) \/ Cas(t) \/ Finish(t)
  \/ FreeVocab
  \/ (vocabFreed /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars /\ WF_vars(FreeVocab) /\ \A t \in Threads : WF_vars(Build(t) \/ Cas(t) \/ Finish(t))

TypeOK ==
  /\ published \in Objects \cup {Null, Unavailable}
  /\ built \in 0..MaxBuilds
  /\ freed \subseteq Objects

(* A thread only uses the published value, and never freed tables. *)
UsesPublished == \A t \in Threads : pc[t] = "use" => cur[t] = published /\ cur[t] # Null
NoUseAfterFree == \A t \in Threads : pc[t] = "use" => cur[t] \notin freed
NoDoubleFree == ~doubleFree

(* Every built table is freed exactly once by the time the vocabulary is freed: losers free theirs, the
   vocabulary frees the published one. *)
NoLeakAtEnd == vocabFreed => freed = 1..built

(* Once published, the pointer never changes (a failed build stays recorded and is not retried). *)
PublishedStable == [][published # Null => published' = published]_vars

EventuallyFreed == <>vocabFreed
=============================================================================
