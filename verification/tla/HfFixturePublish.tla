------------------------- MODULE HfFixturePublish -------------------------

CONSTANT Writers
VARIABLES initial, fixture, staged, published

vars == <<initial, fixture, staged, published>>

Init ==
    /\ initial \in {"absent", "old"}
    /\ fixture = initial
    /\ staged = [w \in Writers |-> "idle"]
    /\ published = FALSE

Write(w) ==
    /\ staged[w] = "idle"
    /\ staged' = [staged EXCEPT ![w] = "partial"]
    /\ UNCHANGED <<initial, fixture, published>>

Finish(w) ==
    /\ staged[w] = "partial"
    /\ staged' = [staged EXCEPT ![w] = "complete"]
    /\ UNCHANGED <<initial, fixture, published>>

Discard(w) ==
    /\ staged[w] # "idle"
    /\ staged' = [staged EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<initial, fixture, published>>

Publish(w) ==
    /\ staged[w] = "complete"
    /\ fixture' = staged[w]
    /\ published' = TRUE
    /\ staged' = [staged EXCEPT ![w] = "idle"]
    /\ UNCHANGED initial

Next == \E w \in Writers : Write(w) \/ Finish(w) \/ Discard(w) \/ Publish(w)

Spec == Init /\ [][Next]_vars

OnlyCompleteFilesArePublished ==
    fixture = (IF published THEN "complete" ELSE initial)

=============================================================================
