------------------------------ MODULE BertChunkCache ------------------------------
(* The raw-text chunk cache of the BERT encoder path (`bert_encode_chunk` in
   native/src/ptok_bpe.c), for chunks that all fall into one two-slot set of the small
   tier and one slot of the wide tier, which is the worst case for eviction.

   The tokens of a chunk are a fixed function of the chunk, modelled as the chunk
   itself. The property is that every call returns the tokens of the chunk it was
   given, whatever was cached, evicted, or cleared before. *)
EXTENDS Naturals

CONSTANTS Chunks,      \* chunk values
          ShortKey,    \* chunks whose key fits a small-tier slot
          FewTokens,   \* chunks whose tokens fit a small-tier slot
          MaxGen       \* the generation counter wraps after this value

ASSUME ShortKey \subseteq Chunks /\ FewTokens \subseteq Chunks /\ MaxGen \in Nat \ {0}

Empty == [key |-> "none", gen |-> 0, val |-> "none", inWide |-> FALSE]

VARIABLES way0, way1,  \* the two slots of the small-tier set
          wide,        \* the wide-tier slot
          gen,         \* current cache generation
          asked, got   \* the last chunk encoded and the tokens returned for it

vars == <<way0, way1, wide, gen, asked, got>>

Init ==
  /\ way0 = Empty /\ way1 = Empty /\ wide = Empty
  /\ gen = 1
  /\ asked = "none" /\ got = "none"

Live(slot, c) == slot.key = c /\ slot.gen = gen

\* The small-tier slot that holds `c`; the first slot wins when both match.
SmallHit(c) == IF Live(way0, c) THEN way0 ELSE IF Live(way1, c) THEN way1 ELSE Empty

Encode(c) ==
  LET small    == IF c \in ShortKey THEN SmallHit(c) ELSE Empty
      smallHit == small.key = c
      inWide   == smallHit /\ small.inWide
      \* The wide tier is read only for a long key or when the small tier points to it.
      readWide == (c \notin ShortKey \/ inWide) /\ Live(wide, c)
  IN
  /\ asked' = c
  /\ gen' = gen
  /\ IF smallHit /\ ~small.inWide THEN
       /\ got' = small.val
       /\ UNCHANGED <<way0, way1, wide>>
     ELSE IF readWide THEN
       /\ got' = wide.val
       /\ UNCHANGED <<way0, way1, wide>>
     ELSE
       \* Miss: compute the tokens and remember them.
       /\ got' = c
       /\ IF c \in ShortKey /\ ~inWide THEN
            /\ way1' = IF way0.gen = gen THEN way0 ELSE way1
            /\ way0' = [key |-> c, gen |-> gen,
                        val |-> IF c \in FewTokens THEN c ELSE "none",
                        inWide |-> c \notin FewTokens]
          ELSE UNCHANGED <<way0, way1>>
       /\ IF c \notin ShortKey \/ c \notin FewTokens THEN
            wide' = [key |-> c, gen |-> gen, val |-> c, inWide |-> FALSE]
          ELSE UNCHANGED wide

\* `ptok_encoder_clear_cache`: a new generation, and a full reset when the counter wraps.
Clear ==
  /\ IF gen = MaxGen THEN
       /\ gen' = 1
       /\ way0' = Empty /\ way1' = Empty /\ wide' = Empty
     ELSE
       /\ gen' = gen + 1
       /\ UNCHANGED <<way0, way1, wide>>
  /\ UNCHANGED <<asked, got>>

Next == Clear \/ \E c \in Chunks : Encode(c)

Spec == Init /\ [][Next]_vars

\* Every call returns the tokens of its own chunk.
ReturnsOwnTokens == got = asked

\* An entry of the current generation never holds another chunk's tokens.
LiveEntriesAreCorrect ==
  /\ \A slot \in {way0, way1} :
       (slot.gen = gen /\ ~slot.inWide) => slot.val = slot.key
  /\ wide.gen = gen => wide.val = wide.key
=============================================================================
