------------------------- MODULE TokenizerCache -------------------------
EXTENDS TLC
VARIABLES disk, phase, result
vars == <<disk, phase, result>>
Init == /\ disk \in {"missing", "corrupt", "valid"}
        /\ phase = "read"
        /\ result = "none"
Read == /\ phase = "read"
        /\ IF disk = "valid"
              THEN /\ phase' = "done" /\ result' = "verified"
              ELSE /\ phase' = "fetch" /\ UNCHANGED result
        /\ UNCHANGED disk
Fetch == /\ phase = "fetch"
         /\ phase' \in {"read", "verified"}
         /\ UNCHANGED <<disk, result>>
Publish == /\ phase = "verified"
           /\ disk' = "valid"
           /\ phase' = "done"
           /\ result' = "verified"
Reuse == /\ phase = "done"
         /\ phase' = "read"
         /\ result' = "none"
         /\ UNCHANGED disk
Spec == Init /\ [][Read \/ Fetch \/ Publish \/ Reuse]_vars
OnlyVerified == result = "verified" => disk = "valid"
Recover == phase = "fetch" => disk # "valid"
=============================================================================
