module PtokHfUnigramSpec

module U8 = FStar.UInt8
module L = FStar.List.Tot

(* ==========================================================================
   1. Phase 2: GPT-2 / HuggingFace `ByteLevel` 256-Byte <-> Unicode Bijection
   ========================================================================== *)

let spec_gpt2_byte_to_cp (b:nat{b < 256}) : cp:nat{cp >= 33 /\ cp <= 323} =
  if b <= 32 then 256 + b
  else if b <= 126 then b
  else if b <= 160 then 162 + b
  else if b = 173 then 323
  else b

let spec_gpt2_cp_to_byte (cp:nat) : option (b:nat{b < 256}) =
  if cp >= 33 && cp <= 126 then Some cp
  else if cp >= 161 && cp <= 172 then Some cp
  else if cp >= 174 && cp <= 255 then Some cp
  else if cp >= 256 && cp <= 288 then Some (cp - 256)
  else if cp >= 289 && cp <= 322 then Some (cp - 162)
  else if cp = 323 then Some 173
  else None

let lemma_gpt2_byte_to_cp_left_inverse (b:nat{b < 256})
  : Lemma (ensures spec_gpt2_cp_to_byte (spec_gpt2_byte_to_cp b) == Some b)
  = ()

let lemma_gpt2_cp_to_byte_canonical (cp:nat)
  : Lemma (ensures (
      match spec_gpt2_cp_to_byte cp with
      | None -> True
      | Some b -> spec_gpt2_byte_to_cp b == cp))
  = ()

let lemma_gpt2_byte_to_cp_injective (b1:nat{b1 < 256}) (b2:nat{b2 < 256})
  : Lemma
      (requires spec_gpt2_byte_to_cp b1 == spec_gpt2_byte_to_cp b2)
      (ensures b1 == b2)
  = lemma_gpt2_byte_to_cp_left_inverse b1;
    lemma_gpt2_byte_to_cp_left_inverse b2

(* ==========================================================================
   2. Phase 2: Canonical SentencePiece `<0xXX>` Hex-Byte Fallback Bijection
   ========================================================================== *)

let spec_hex_nibble_enc (v:nat{v < 16}) : c:nat{c < 128} =
  if v < 10 then 48 + v else 55 + v

let spec_hex_nibble_dec (c:nat) : option (v:nat{v < 16}) =
  if c >= 48 && c <= 57 then Some (c - 48)
  else if c >= 65 && c <= 70 then Some (c - 55)
  else None

let spec_encode_byte_fallback_tok (b:nat{b < 256}) : list nat =
  [60; 48; 120; spec_hex_nibble_enc (b / 16); spec_hex_nibble_enc (b % 16); 62]

let spec_decode_byte_fallback_tok (cs:list nat) : option (b:nat{b < 256}) =
  match cs with
  | [c0; c1; c2; hi; lo; c5] ->
    if c0 = 60 && c1 = 48 && c2 = 120 && c5 = 62 then (
      match spec_hex_nibble_dec hi, spec_hex_nibble_dec lo with
      | Some vh, Some vl -> Some (vh * 16 + vl)
      | _, _ -> None
    ) else None
  | _ -> None

let lemma_byte_fallback_roundtrip (b:nat{b < 256})
  : Lemma (ensures spec_decode_byte_fallback_tok (spec_encode_byte_fallback_tok b) == Some b)
  = ()

let lemma_byte_fallback_canonical (cs:list nat)
  : Lemma (ensures (
      match spec_decode_byte_fallback_tok cs with
      | None -> True
      | Some b -> cs == spec_encode_byte_fallback_tok b))
  = match cs with
    | [_; _; _; _; _; _] -> ()
    | _ -> ()

(* ==========================================================================
   3. Phase 2: SentencePiece / HuggingFace Metaspace (`▁` U+2581) Invertibility
   ========================================================================== *)

let rec no_metaspace_bytes (bs:list U8.t) : Tot bool (decreases bs) =
  match bs with
  | [] -> true
  | b0 :: rest ->
    (match rest with
     | b1 :: b2 :: _ ->
       if b0 = 0xE2uy && b1 = 0x96uy && b2 = 0x81uy then false
       else no_metaspace_bytes rest
     | _ -> no_metaspace_bytes rest)

let lemma_no_metaspace_non_vacuous ()
  : Lemma (ensures
      no_metaspace_bytes [] == true /\
      no_metaspace_bytes [0xE2uy; 0x96uy; 0x81uy] == false /\
      no_metaspace_bytes [0xE3uy; 0x96uy; 0x81uy] == true /\
      no_metaspace_bytes [0xE2uy; 0x97uy; 0x81uy] == true /\
      no_metaspace_bytes [0xE2uy; 0x96uy; 0x82uy] == true)
  = assert_norm (
      no_metaspace_bytes [] == true /\
      no_metaspace_bytes [0xE2uy; 0x96uy; 0x81uy] == false /\
      no_metaspace_bytes [0xE3uy; 0x96uy; 0x81uy] == true /\
      no_metaspace_bytes [0xE2uy; 0x97uy; 0x81uy] == true /\
      no_metaspace_bytes [0xE2uy; 0x96uy; 0x82uy] == true)

let rec metaspace_replace_spaces (bs:list U8.t) : Tot (list U8.t) (decreases bs) =
  match bs with
  | [] -> []
  | b :: rest ->
    if b = 0x20uy then 0xE2uy :: 0x96uy :: 0x81uy :: metaspace_replace_spaces rest
    else b :: metaspace_replace_spaces rest

let rec metaspace_restore_spaces (bs:list U8.t) : Tot (list U8.t) (decreases bs) =
  match bs with
  | [] -> []
  | b0 :: rest ->
    (match rest with
     | b1 :: b2 :: tail ->
       if b0 = 0xE2uy && b1 = 0x96uy && b2 = 0x81uy then
         0x20uy :: metaspace_restore_spaces tail
       else
         b0 :: metaspace_restore_spaces rest
     | _ -> b0 :: metaspace_restore_spaces rest)

let rec lemma_metaspace_never_roundtrip (bs:list U8.t)
  : Lemma
      (requires no_metaspace_bytes bs)
      (ensures metaspace_restore_spaces (metaspace_replace_spaces bs) == bs)
      (decreases bs)
  = match bs with
    | [] -> ()
    | b0 :: rest ->
      lemma_metaspace_never_roundtrip rest;
      if b0 = 0x20uy then ()
      else (
        match rest with
        | [] -> ()
        | b1 :: rest2 ->
          if b1 = 0x20uy then ()
          else (
            match rest2 with
            | [] -> ()
            | b2 :: _ -> ()
          )
      )

let spec_metaspace_encode_always (bs:list U8.t) : list U8.t =
  match bs with
  | [] -> []
  | _ -> 0xE2uy :: 0x96uy :: 0x81uy :: metaspace_replace_spaces bs

let spec_metaspace_decode_always (bs:list U8.t) : list U8.t =
  match metaspace_restore_spaces bs with
  | 0x20uy :: tail -> tail
  | other -> other

let lemma_metaspace_always_roundtrip (bs:list U8.t)
  : Lemma
      (requires no_metaspace_bytes bs)
      (ensures spec_metaspace_decode_always (spec_metaspace_encode_always bs) == bs)
  = match bs with
    | [] -> ()
    | _ -> lemma_metaspace_never_roundtrip bs

(* ==========================================================================
   4. Phase 3: SentencePiece / HuggingFace Unigram Viterbi Soundness & Optimality
   ========================================================================== *)

type tok_id = nat

type unigram_entry = {
  ue_bytes : list U8.t;
  ue_score : int;
}

type unigram_vocab = tok_id -> Tot (option unigram_entry)

let rec spec_unigram_decode (v:unigram_vocab) (toks:list tok_id)
  : Tot (option (list U8.t)) (decreases toks)
  = match toks with
    | [] -> Some []
    | hd :: tl ->
      (match v hd, spec_unigram_decode v tl with
       | Some e, Some rest -> Some (L.append e.ue_bytes rest)
       | _, _ -> None)

let rec spec_unigram_score (v:unigram_vocab) (toks:list tok_id)
  : Tot int (decreases toks)
  = match toks with
    | [] -> 0
    | hd :: tl ->
      (match v hd with
       | Some e -> e.ue_score + spec_unigram_score v tl
       | None -> 0)

let byte_complete_unigram (v:unigram_vocab) (bt:U8.t -> Tot tok_id) : prop =
  forall (b:U8.t).
    (match v (bt b) with
     | Some e -> e.ue_bytes == [b]
     | None -> False)

let lemma_viterbi_step_sound
  (v:unigram_vocab)
  (hd:tok_id)
  (tl:list tok_id)
  (suffix:list U8.t)
  : Lemma
      (requires
        Some? (v hd) /\
        spec_unigram_decode v tl == Some suffix)
      (ensures (
        let Some e = v hd in
        spec_unigram_decode v (hd :: tl) == Some (L.append e.ue_bytes suffix) /\
        spec_unigram_score v (hd :: tl) == e.ue_score + spec_unigram_score v tl))
  = ()

let rec lemma_append_cancel_left (p s1 s2:list U8.t)
  : Lemma
      (requires L.append p s1 == L.append p s2)
      (ensures s1 == s2)
      (decreases p)
  = match p with
    | [] -> ()
    | _ :: tl -> lemma_append_cancel_left tl s1 s2

let lemma_viterbi_optimal_substructure
  (v:unigram_vocab)
  (bs:list U8.t)
  (hd:tok_id)
  (suffix:list U8.t)
  (best_tl:list tok_id)
  (any_tl:list tok_id)
  : Lemma
      (requires (
        match v hd with
        | None -> False
        | Some e ->
          bs == L.append e.ue_bytes suffix /\
          spec_unigram_decode v best_tl == Some suffix /\
          spec_unigram_decode v (hd :: any_tl) == Some bs /\
          (forall (cand:list tok_id).
             spec_unigram_decode v cand == Some suffix ==>
             spec_unigram_score v best_tl >= spec_unigram_score v cand)))
      (ensures
        spec_unigram_decode v (hd :: best_tl) == Some bs /\
        spec_unigram_score v (hd :: best_tl) >= spec_unigram_score v (hd :: any_tl))
  = let Some e = v hd in
    let Some s_any = spec_unigram_decode v any_tl in
    lemma_append_cancel_left e.ue_bytes suffix s_any
