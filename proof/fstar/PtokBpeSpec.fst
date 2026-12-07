module PtokBpeSpec

module U8 = FStar.UInt8
module L = FStar.List.Tot

(* Pure specification of Byte-Level BPE:
   1. Every single byte 0..255 maps to an assigned 1-byte token.
   2. Unassigned gap token IDs map to None and are rejected on decode.
   3. Any valid pairwise merge strictly shrinks token list length by 1 and
      preserves exact decoded byte concatenation.
   4. Greedy (rank, left_index) BPE terminates and satisfies lossless round-trip
      `spec_decode_tokens vocab (spec_bpe_encode ...) == Some bytes` for ALL byte sequences. *)

type tok_id = nat
type vocab_fn = tok_id -> Tot (option (list U8.t))

let rec spec_decode_tokens (v:vocab_fn) (toks:list tok_id) : Tot (option (list U8.t)) (decreases toks) =
  match toks with
  | [] -> Some []
  | hd :: tl ->
    (match v hd, spec_decode_tokens v tl with
     | Some bs, Some rest -> Some (L.append bs rest)
     | _, _ -> None)

type byte_tok_fn = U8.t -> Tot tok_id

let valid_byte_vocab (v:vocab_fn) (bt:byte_tok_fn) : prop =
  forall (b:U8.t). v (bt b) == Some [b]

let rec spec_init_byte_tokens (bt:byte_tok_fn) (bs:list U8.t) : Tot (list tok_id) (decreases bs) =
  match bs with
  | [] -> []
  | b :: rest -> bt b :: spec_init_byte_tokens bt rest

let rec lemma_init_decode_roundtrip (v:vocab_fn) (bt:byte_tok_fn) (bs:list U8.t)
  : Lemma
      (requires valid_byte_vocab v bt)
      (ensures
        L.length (spec_init_byte_tokens bt bs) == L.length bs /\
        spec_decode_tokens v (spec_init_byte_tokens bt bs) == Some bs)
      (decreases bs)
  = match bs with
    | [] -> ()
    | _ :: rest -> lemma_init_decode_roundtrip v bt rest

let valid_merge_rule (v:vocab_fn) (t1 t2 tm:tok_id) : prop =
  match v t1, v t2, v tm with
  | Some s1, Some s2, Some sm -> sm == L.append s1 s2
  | _, _, _ -> False

let rec merge_at (toks:list tok_id) (idx:nat) (tm:tok_id)
  : Pure (list tok_id)
      (requires idx + 1 < L.length toks)
      (ensures fun res -> L.length res + 1 == L.length toks)
      (decreases idx)
  = match toks with
    | a :: b :: rest ->
      if idx = 0 then tm :: rest
      else a :: merge_at (b :: rest) (idx - 1) tm

let rec lemma_append_assoc_u8 (a b c:list U8.t)
  : Lemma (ensures L.append (L.append a b) c == L.append a (L.append b c))
          (decreases a)
  = match a with
    | [] -> ()
    | _ :: tl -> lemma_append_assoc_u8 tl b c

let rec lemma_merge_at_preserves_decode
  (v:vocab_fn)
  (toks:list tok_id)
  (idx:nat{idx + 1 < L.length toks})
  (tm:tok_id)
  : Lemma
      (requires valid_merge_rule v (L.index toks idx) (L.index toks (idx + 1)) tm)
      (ensures spec_decode_tokens v (merge_at toks idx tm) == spec_decode_tokens v toks)
      (decreases idx)
  = match toks with
    | a :: b :: rest ->
      if idx = 0 then (
        match v a, v b, spec_decode_tokens v rest with
        | Some sa, Some sb, Some sr -> lemma_append_assoc_u8 sa sb sr
        | _, _, _ -> ()
      ) else (
        lemma_merge_at_preserves_decode v (b :: rest) (idx - 1) tm
      )

(* Pair merge oracle returning Some (rank, merged_tok_id) when mergeable *)
type pair_oracle = tok_id -> tok_id -> Tot (option (nat & tok_id))

let sound_pair_oracle (v:vocab_fn) (oracle:pair_oracle) : prop =
  forall (t1 t2:tok_id).
    (match oracle t1 t2 with
     | None -> True
     | Some (_, tm) -> valid_merge_rule v t1 t2 tm)

type best_cand = {
  bc_idx  : nat;
  bc_rank : nat;
  bc_tok  : tok_id;
}

(* Scans adjacent pairs left-to-right, keeping strictly smaller rank (so ties keep leftmost index) *)
let rec find_best_pair_aux
  (oracle:pair_oracle)
  (toks:list tok_id)
  (offset:nat)
  (acc:option best_cand)
  : Pure (option best_cand)
      (requires (
        match acc with
        | None -> True
        | Some c -> c.bc_idx < offset))
      (ensures fun res ->
        match res with
        | None -> acc == None
        | Some c ->
          (match acc with
           | None -> offset <= c.bc_idx /\ c.bc_idx + 1 < offset + L.length toks
           | Some prev ->
             (c == prev) \/
             (offset <= c.bc_idx /\ c.bc_idx + 1 < offset + L.length toks /\ c.bc_rank < prev.bc_rank)))
      (decreases toks)
  = match toks with
    | [] -> acc
    | [_] -> acc
    | t1 :: t2 :: rest ->
      let next_acc =
        match oracle t1 t2, acc with
        | None, _ -> acc
        | Some (r, tm), None -> Some ({ bc_idx = offset; bc_rank = r; bc_tok = tm })
        | Some (r, tm), Some prev ->
          if r < prev.bc_rank then Some ({ bc_idx = offset; bc_rank = r; bc_tok = tm })
          else acc
      in
      find_best_pair_aux oracle (t2 :: rest) (offset + 1) next_acc

let rec lemma_find_best_sound
  (v:vocab_fn)
  (oracle:pair_oracle)
  (full:list tok_id)
  (suffix:list tok_id)
  (offset:nat)
  (acc:option best_cand)
  : Lemma
      (requires
        sound_pair_oracle v oracle /\
        offset + L.length suffix == L.length full /\
        (forall (k:nat). k < L.length suffix ==> L.index suffix k == L.index full (offset + k)) /\
        (match acc with
         | None -> True
         | Some c ->
           c.bc_idx < offset /\
           c.bc_idx + 1 < L.length full /\
           valid_merge_rule v (L.index full c.bc_idx) (L.index full (c.bc_idx + 1)) c.bc_tok))
      (ensures (
        match find_best_pair_aux oracle suffix offset acc with
        | None -> True
        | Some c ->
          c.bc_idx + 1 < L.length full /\
          valid_merge_rule v (L.index full c.bc_idx) (L.index full (c.bc_idx + 1)) c.bc_tok))
      (decreases suffix)
  = match suffix with
    | [] -> ()
    | [_] -> ()
    | t1 :: t2 :: rest ->
      assert (L.index suffix 0 == t1 /\ L.index suffix 1 == t2);
      assert (L.index full offset == t1 /\ L.index full (offset + 1) == t2);
      let next_acc =
        match oracle t1 t2, acc with
        | None, _ -> acc
        | Some (r, tm), None -> Some ({ bc_idx = offset; bc_rank = r; bc_tok = tm })
        | Some (r, tm), Some prev ->
          if r < prev.bc_rank then Some ({ bc_idx = offset; bc_rank = r; bc_tok = tm })
          else acc
      in
      let tail = t2 :: rest in
      let step_idx (k:nat{k < L.length tail})
        : Lemma (L.index tail k == L.index full ((offset + 1) + k))
        = assert (1 + k < L.length suffix);
          assert (L.index suffix (1 + k) == L.index full (offset + (1 + k)))
      in
      FStar.Classical.forall_intro step_idx;
      lemma_find_best_sound v oracle full tail (offset + 1) next_acc

let rec spec_bpe_merge_loop
  (v:vocab_fn)
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (toks:list tok_id)
  : Pure (list tok_id)
      (requires True)
      (ensures fun res ->
        L.length res <= L.length toks /\
        (Cons? toks ==> Cons? res) /\
        spec_decode_tokens v res == spec_decode_tokens v toks)
      (decreases (L.length toks))
  = lemma_find_best_sound v oracle toks toks 0 None;
    match find_best_pair_aux oracle toks 0 None with
    | None -> toks
    | Some c ->
      lemma_merge_at_preserves_decode v toks c.bc_idx c.bc_tok;
      let merged = merge_at toks c.bc_idx c.bc_tok in
      spec_bpe_merge_loop v oracle merged

let spec_bpe_encode_piece
  (v:vocab_fn)
  (bt:byte_tok_fn{valid_byte_vocab v bt})
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (bs:list U8.t)
  : Pure (list tok_id)
      (requires True)
      (ensures fun toks ->
        L.length toks <= L.length bs /\
        (Cons? bs ==> Cons? toks) /\
        spec_decode_tokens v toks == Some bs)
  = lemma_init_decode_roundtrip v bt bs;
    spec_bpe_merge_loop v oracle (spec_init_byte_tokens bt bs)

(* Unassigned gap token rejection law: any gap ID (`v bad == None`) forces decode failure *)
let rec lemma_unassigned_gap_rejected (v:vocab_fn) (toks:list tok_id) (k:nat{k < L.length toks})
  : Lemma
      (requires v (L.index toks k) == None)
      (ensures spec_decode_tokens v toks == None)
      (decreases k)
  = match toks with
    | _ :: tl ->
      if k = 0 then ()
      else lemma_unassigned_gap_rejected v tl (k - 1)
