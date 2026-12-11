------------------------- MODULE HfFixturePublish -------------------------

CONSTANTS Writers, Files
VARIABLES initial, published, staged

vars == <<initial, published, staged>>

Init ==
    /\ initial \in {{}, Files}
    /\ published = [previous |-> initial, current |-> {}]
    /\ staged = [w \in Writers |-> {}]

Download(w, f) ==
    /\ f \in Files \ staged[w]
    /\ staged' = [staged EXCEPT ![w] = @ \cup {f}]
    /\ UNCHANGED <<initial, published>>

Discard(w) ==
    /\ staged[w] # {}
    /\ staged' = [staged EXCEPT ![w] = {}]
    /\ UNCHANGED <<initial, published>>

PublishOrReuse(w) ==
    /\ staged[w] = Files
    /\ published' = IF published.current = {}
                       THEN [published EXCEPT !.current = staged[w]]
                       ELSE published
    /\ staged' = [staged EXCEPT ![w] = {}]
    /\ UNCHANGED initial

Next ==
    \E w \in Writers :
        (\E f \in Files : Download(w, f)) \/ Discard(w) \/ PublishOrReuse(w)

Spec == Init /\ [][Next]_vars

OnlyCompleteBundlesArePublished ==
    /\ published.previous = initial
    /\ published.current \in {{}, Files}

=============================================================================
