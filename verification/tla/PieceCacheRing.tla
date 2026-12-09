---------------------------- MODULE PieceCacheRing ----------------------------
(* The ring arena of the piece cache (`piece_cache_store`, `piece_cache_clear`, `piece_entry_live` in
   native/src/ptok_bpe.c).

   Records of 1..MaxLen cells are appended at the cursor (lap, off). A record that does not fit before the
   end of the arena starts the next lap. Clearing moves the cursor two laps ahead. Before the lap counter
   would pass LapLimit, the index is emptied and counting restarts at FirstLap.

   Each arena cell remembers the record that wrote it last. The index is modelled as every entry ever
   stored (the encoder's buckets can only drop entries, which cannot make a live entry wrong).

   Safety: an entry that `piece_entry_live` accepts still has all its cells. Freshness: the record stored
   last, if nothing cleared or emptied the index since, is accepted. *)
EXTENDS Naturals, FiniteSets

CONSTANTS Cap, MaxLen, FirstLap, LapLimit, MaxRecords

ASSUME Cap \in Nat /\ MaxLen \in 1..Cap /\ FirstLap \in Nat /\ LapLimit > FirstLap + 2

VARIABLES lap, off, cells, entries, nextId, last

vars == <<lap, off, cells, entries, nextId, last>>

Entry == [id : Nat, lap : Nat, off : Nat, len : 1..MaxLen]

Live(e) == e.lap = lap \/ (e.lap + 1 = lap /\ off <= e.off)

Init ==
  /\ lap = FirstLap
  /\ off = 0
  /\ cells = [k \in 0..(Cap - 1) |-> 0]
  /\ entries = {}
  /\ nextId = 1
  /\ last = 0

(* The cursor and index after moving `by` laps ahead (`piece_cursor_advance_laps`). *)
AdvLap(l, by) == IF l > LapLimit - by THEN FirstLap ELSE l + by
AdvEntries(l, by, es) == IF l > LapLimit - by THEN {} ELSE es

Store(len) ==
  /\ nextId <= MaxRecords
  /\ LET wraps == off + len > Cap
         l1 == IF wraps THEN AdvLap(lap, 1) ELSE lap
         o1 == IF wraps THEN 0 ELSE off
         es1 == IF wraps THEN AdvEntries(lap, 1, entries) ELSE entries
     IN /\ lap' = l1
        /\ off' = o1 + len
        /\ cells' = [k \in 0..(Cap - 1) |-> IF k >= o1 /\ k < o1 + len THEN nextId ELSE cells[k]]
        /\ entries' = es1 \cup {[id |-> nextId, lap |-> l1, off |-> o1, len |-> len]}
        /\ nextId' = nextId + 1
        /\ last' = nextId

Clear ==
  /\ lap' = AdvLap(lap, 2)
  /\ off' = 0
  /\ entries' = AdvEntries(lap, 2, entries)
  /\ last' = 0
  /\ UNCHANGED <<cells, nextId>>

Next == (\E len \in 1..MaxLen : Store(len)) \/ Clear

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ lap \in FirstLap..LapLimit
  /\ off \in 0..Cap
  /\ entries \subseteq Entry

(* Every accepted entry still holds its own cells. *)
Safe == \A e \in entries : Live(e) => \A k \in e.off..(e.off + e.len - 1) : cells[k] = e.id

(* The record stored last is accepted. *)
Fresh == last # 0 => \E e \in entries : e.id = last /\ Live(e)

(* A record never crosses the end of the arena. *)
InArena == \A e \in entries : e.off + e.len <= Cap

LapBound == lap <= LapLimit

(* After a clear, no entry is accepted. *)
ClearInvalidates ==
  [][nextId' = nextId /\ last' = 0 => \A e \in entries' : ~(e.lap = lap' \/ (e.lap + 1 = lap' /\ off' <= e.off))]_vars
=============================================================================
