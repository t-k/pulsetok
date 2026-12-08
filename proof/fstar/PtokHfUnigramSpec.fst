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

(* ==========================================================================
   5. UAX #15 Hangul Algorithmic Syllable Decomposition & Composition Bijection
   ========================================================================== *)

let hangul_sbase : nat = 44032  (* 0xAC00 *)
let hangul_lbase : nat = 4352   (* 0x1100 *)
let hangul_vbase : nat = 4449   (* 0x1161 *)
let hangul_tbase : nat = 4519   (* 0x11A7 *)
let hangul_lcount : nat = 19
let hangul_vcount : nat = 21
let hangul_tcount : nat = 28
let hangul_ncount : nat = 588   (* 21 * 28 *)
let hangul_scount : nat = 11172 (* 19 * 588 *)

type hangul_syllable = cp:nat{cp >= hangul_sbase /\ cp < hangul_sbase + hangul_scount}
type hangul_jamo_triple = {
  hj_l: (l:nat{l >= hangul_lbase /\ l < hangul_lbase + hangul_lcount});
  hj_v: (v:nat{v >= hangul_vbase /\ v < hangul_vbase + hangul_vcount});
  hj_t: (t:nat{t >= hangul_tbase /\ t < hangul_tbase + hangul_tcount});
}

let spec_hangul_decompose (s:hangul_syllable) : hangul_jamo_triple =
  let s_idx = s - hangul_sbase in
  let l = hangul_lbase + (s_idx / hangul_ncount) in
  let v = hangul_vbase + ((s_idx % hangul_ncount) / hangul_tcount) in
  let t = hangul_tbase + (s_idx % hangul_tcount) in
  { hj_l = l; hj_v = v; hj_t = t }

let spec_hangul_compose (j:hangul_jamo_triple) : hangul_syllable =
  let l_idx = j.hj_l - hangul_lbase in
  let v_idx = j.hj_v - hangul_vbase in
  let t_idx = j.hj_t - hangul_tbase in
  hangul_sbase + (l_idx * hangul_vcount + v_idx) * hangul_tcount + t_idx

let lemma_hangul_decomp_compose_roundtrip (s:hangul_syllable)
  : Lemma (ensures spec_hangul_compose (spec_hangul_decompose s) == s)
  = ()

let lemma_hangul_compose_decomp_roundtrip (j:hangul_jamo_triple)
  : Lemma (ensures spec_hangul_decompose (spec_hangul_compose j) == j)
  = ()

(* ==========================================================================
   6. WordPiece Greedy Subword Segmentation & Prefix-Stripping Soundness
   ========================================================================== *)

type wp_vocab = tok_id -> Tot (option (list U8.t))

let rec spec_strip_prefix (pfx s:list U8.t) : Tot (option (list U8.t)) (decreases pfx) =
  match pfx, s with
  | [], _ -> Some s
  | p :: ps, x :: xs -> if p = x then spec_strip_prefix ps xs else None
  | _ :: _, [] -> None

let rec lemma_strip_prefix_append (pfx rest:list U8.t)
  : Lemma (ensures spec_strip_prefix pfx (L.append pfx rest) == Some rest)
          (decreases pfx)
  = match pfx with
    | [] -> ()
    | _ :: tl -> lemma_strip_prefix_append tl rest

let rec lemma_strip_prefix_sound (pfx s rest:list U8.t)
  : Lemma
      (requires spec_strip_prefix pfx s == Some rest)
      (ensures s == L.append pfx rest)
      (decreases pfx)
  = match pfx, s with
    | [], _ -> ()
    | _ :: ps, _ :: xs -> lemma_strip_prefix_sound ps xs rest

let rec spec_wp_decode_cont
  (v:wp_vocab)
  (cont_pfx:list U8.t)
  (toks:list tok_id)
  : Tot (option (list U8.t)) (decreases toks)
  = match toks with
    | [] -> Some []
    | id :: tl ->
      (match v id with
       | None -> None
       | Some surf ->
         (match spec_strip_prefix cont_pfx surf, spec_wp_decode_cont v cont_pfx tl with
          | Some piece, Some rest -> Some (L.append piece rest)
          | _, _ -> None))

let spec_wordpiece_decode_word
  (v:wp_vocab)
  (cont_pfx:list U8.t)
  (toks:list tok_id)
  : Tot (option (list U8.t))
  = match toks with
    | [] -> Some []
    | hd :: tl ->
      (match v hd, spec_wp_decode_cont v cont_pfx tl with
       | Some first_surf, Some rest -> Some (L.append first_surf rest)
       | _, _ -> None)

(* Abstract greedy longest-match oracle returning a positive-length split `(tok, rem)`
   satisfying `v tok == Some (expected_pfx ++ matched)` and `bs == matched ++ rem` with `|rem| < |bs|`. *)
noeq type wp_step_result (v:wp_vocab) (req_pfx bs:list U8.t) = {
  ws_id: tok_id;
  ws_matched: (m:list U8.t{Cons? m});
  ws_rem: (r:list U8.t{
    bs == L.append ws_matched r /\
    L.length r < L.length bs /\
    v ws_id == Some (L.append req_pfx ws_matched)});
}

type wp_step_oracle (v:wp_vocab) =
  (req_pfx:list U8.t) -> (bs:list U8.t{Cons? bs}) -> Tot (option (wp_step_result v req_pfx bs))

let rec spec_wp_encode_cont
  (v:wp_vocab)
  (cont_pfx:list U8.t)
  (oracle:wp_step_oracle v)
  (bs:list U8.t)
  : Pure (option (list tok_id))
      (requires True)
      (ensures fun r ->
        match r with
        | None -> True
        | Some toks -> spec_wp_decode_cont v cont_pfx toks == Some bs)
      (decreases (L.length bs))
  = match bs with
    | [] -> Some []
    | _ :: _ ->
      (match oracle cont_pfx bs with
       | None -> None
       | Some stp ->
         lemma_strip_prefix_append cont_pfx stp.ws_matched;
         (match spec_wp_encode_cont v cont_pfx oracle stp.ws_rem with
          | None -> None
          | Some tl -> Some (stp.ws_id :: tl)))

let spec_wordpiece_encode_word
  (v:wp_vocab)
  (cont_pfx:list U8.t)
  (unk_id:tok_id)
  (max_chars:nat)
  (n_chars:nat)
  (oracle:wp_step_oracle v)
  (bs:list U8.t{Cons? bs})
  : Pure (list tok_id)
      (requires True)
      (ensures fun toks ->
        Cons? toks /\
        (toks == [unk_id] \/
         (n_chars <= max_chars /\ spec_wordpiece_decode_word v cont_pfx toks == Some bs)))
  = if n_chars > max_chars then [unk_id]
    else
      match oracle [] bs with
      | None -> [unk_id]
      | Some stp ->
        (match spec_wp_encode_cont v cont_pfx oracle stp.ws_rem with
         | None -> [unk_id]
         | Some tl -> stp.ws_id :: tl)

let lemma_wordpiece_two_piece_at_max_chars
  (v:wp_vocab)
  (cont_pfx:list U8.t)
  (unk_id:tok_id)
  (max_chars:nat)
  (oracle:wp_step_oracle v)
  (bs:list U8.t{Cons? bs})
  (stp0:wp_step_result v [] bs)
  (stp1:wp_step_result v cont_pfx stp0.ws_rem)
  : Lemma
      (requires
        Cons? stp0.ws_rem /\
        stp1.ws_rem == [] /\
        oracle [] bs == Some stp0 /\
        oracle cont_pfx stp0.ws_rem == Some stp1)
      (ensures
        spec_wordpiece_encode_word v cont_pfx unk_id max_chars max_chars oracle bs ==
        [stp0.ws_id; stp1.ws_id])
  = ()
