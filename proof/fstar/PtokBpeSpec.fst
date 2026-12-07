module PtokBpeSpec

module U8 = FStar.UInt8
module L = FStar.List.Tot
module LP = FStar.List.Tot.Properties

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

(* ============================================================================
   Phase 3+: Local-to-Global Pair-Boundary BPE Optimality Theorem
   Proves that if a segmentation `[T_0, T_1, ..., T_{m-1}]` of `bs` satisfies:
     - `m = 1` and `spec_bpe_encode_piece bs == [T_0]`, OR
     - `m >= 2` and for every adjacent pair `(T_k, T_{k+1})`,
       `spec_bpe_encode_piece (bytes(T_k) ++ bytes(T_{k+1})) == [T_k, T_{k+1}]`,
   then global greedy BPE on the entire `bs` produces `[T_0, T_1, ..., T_{m-1}]`!
   This mechanically justifies both Pair-Verified Linear Backtracking BPE and
   Seam-Verified Multi-Thread Single-Piece Parallel BPE.
   ============================================================================ *)

let positive_token_lengths (v:vocab_fn) : prop =
  forall (t:tok_id).
    (match v t with
     | None -> True
     | Some bs -> Cons? bs)

(* Checks whether `toks` has an exact token boundary at decoded byte offset `cut` *)
let rec has_byte_cut (v:vocab_fn) (toks:list tok_id) (cut:nat)
  : Tot (b:bool{(Nil? toks /\ cut > 0) ==> b == false}) (decreases toks) =
  if cut = 0 then true
  else
    match toks with
    | [] -> false
    | hd :: tl ->
      (match v hd with
       | None -> false
       | Some bs ->
         let n = L.length bs in
         if n > cut then false
         else has_byte_cut v tl (cut - n))

let rec lemma_merge_cannot_create_cut
  (v:vocab_fn)
  (toks:list tok_id)
  (idx:nat{idx + 1 < L.length toks})
  (tm:tok_id)
  (cut:nat)
  : Lemma
      (requires valid_merge_rule v (L.index toks idx) (L.index toks (idx + 1)) tm /\
                has_byte_cut v (merge_at toks idx tm) cut == true)
      (ensures has_byte_cut v toks cut == true)
      (decreases idx)
  = if cut = 0 then ()
    else
      match toks with
      | a :: b :: rest ->
        if idx = 0 then (
          match v a, v b, v tm with
          | Some sa, Some sb, Some sm ->
            LP.append_length sa sb;
            assert (L.length sm == L.length sa + L.length sb);
            assert (L.length sm <= cut);
            assert (cut - L.length sa - L.length sb == cut - L.length sm)
        ) else (
          match v a with
          | Some sa ->
            assert (L.length sa <= cut);
            if cut - L.length sa = 0 then ()
            else lemma_merge_cannot_create_cut v (b :: rest) (idx - 1) tm (cut - L.length sa)
        )

let rec lemma_merge_loop_cannot_create_cut
  (v:vocab_fn)
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (toks:list tok_id)
  (cut:nat)
  : Lemma
      (requires has_byte_cut v toks cut == false)
      (ensures has_byte_cut v (spec_bpe_merge_loop v oracle toks) cut == false)
      (decreases (L.length toks))
  = lemma_find_best_sound v oracle toks toks 0 None;
    match find_best_pair_aux oracle toks 0 None with
    | None -> ()
    | Some c ->
      let merged = merge_at toks c.bc_idx c.bc_tok in
      if has_byte_cut v merged cut then
        lemma_merge_cannot_create_cut v toks c.bc_idx c.bc_tok cut
      else
        lemma_merge_loop_cannot_create_cut v oracle merged cut

let rec lemma_index_app1 (#a:Type) (l1 l2:list a) (i:nat{i < L.length l1})
  : Lemma
      (ensures i < L.length (L.append l1 l2) /\ L.index (L.append l1 l2) i == L.index l1 i)
      (decreases i)
  = LP.append_length l1 l2;
    match l1 with
    | _ :: tl ->
      if i = 0 then ()
      else lemma_index_app1 tl l2 (i - 1)

let rec lemma_index_app2 (#a:Type) (l1 l2:list a) (i:nat{L.length l1 <= i /\ i < L.length l1 + L.length l2})
  : Lemma
      (ensures i < L.length (L.append l1 l2) /\ L.index (L.append l1 l2) i == L.index l2 (i - L.length l1))
      (decreases l1)
  = LP.append_length l1 l2;
    match l1 with
    | [] -> ()
    | _ :: tl -> lemma_index_app2 tl l2 (i - 1)

(* Merging the last token of `left_seg` with the first token of `right_seg`
   strictly destroys the byte cut at `|bytes(left_seg)|` when all tokens are non-empty! *)
let rec lemma_cross_merge_destroys_cut
  (v:vocab_fn{positive_token_lengths v})
  (left_seg:list tok_id{Cons? left_seg})
  (right_seg:list tok_id{Cons? right_seg})
  (tm:tok_id)
  : Lemma
      (requires (
        L.length (L.append left_seg right_seg) == L.length left_seg + L.length right_seg /\
        Some? (spec_decode_tokens v left_seg) /\
        valid_merge_rule v
          (L.index (L.append left_seg right_seg) (L.length left_seg - 1))
          (L.index (L.append left_seg right_seg) (L.length left_seg))
          tm))
      (ensures (
        let Some lbytes = spec_decode_tokens v left_seg in
        has_byte_cut v
          (merge_at (L.append left_seg right_seg) (L.length left_seg - 1) tm)
          (L.length lbytes) == false))
      (decreases left_seg)
  = match left_seg with
    | [last_l] ->
      let hd_r :: _ = right_seg in
      let Some sl = v last_l in
      let Some sr = v hd_r in
      let Some sm = v tm in
      LP.append_length sl sr;
      assert (L.length sl >= 1 /\ L.length sr >= 1);
      assert (L.length sm == L.length sl + L.length sr);
      LP.append_l_nil sl;
      assert (spec_decode_tokens v [last_l] == Some sl);
      assert (L.length sm > L.length sl)
    | hd_l :: tl_l ->
      let Some shd = v hd_l in
      let Some stl = spec_decode_tokens v tl_l in
      LP.append_length shd stl;
      assert (L.length shd >= 1 /\ L.length stl >= 1);
      LP.append_length tl_l right_seg;
      lemma_index_app1 left_seg right_seg (L.length left_seg - 1);
      lemma_index_app2 left_seg right_seg (L.length left_seg);
      lemma_index_app1 tl_l right_seg (L.length tl_l - 1);
      lemma_index_app2 tl_l right_seg (L.length tl_l);
      lemma_cross_merge_destroys_cut v tl_l right_seg tm

(* Optimality characterization of `find_best_pair_aux` *)
let prio_le (r1 i1 r2 i2:nat) : bool =
  r1 < r2 || (r1 = r2 && i1 <= i2)

let is_best_in (oracle:pair_oracle) (toks:list tok_id) (c:best_cand) : prop =
  c.bc_idx + 1 < L.length toks /\
  oracle (L.index toks c.bc_idx) (L.index toks (c.bc_idx + 1)) == Some (c.bc_rank, c.bc_tok) /\
  (forall (j:nat{j + 1 < L.length toks}).
     (match oracle (L.index toks j) (L.index toks (j + 1)) with
      | None -> True
      | Some (rj, _) -> prio_le c.bc_rank c.bc_idx rj j == true))

let lemma_is_best_unique (oracle:pair_oracle) (toks:list tok_id) (c1 c2:best_cand)
  : Lemma
      (requires is_best_in oracle toks c1 /\ is_best_in oracle toks c2)
      (ensures c1 == c2)
  = assert (prio_le c1.bc_rank c1.bc_idx c2.bc_rank c2.bc_idx == true);
    assert (prio_le c2.bc_rank c2.bc_idx c1.bc_rank c1.bc_idx == true);
    assert (c1.bc_idx == c2.bc_idx)

let rec lemma_find_best_characterization
  (oracle:pair_oracle)
  (full:list tok_id)
  (suffix:list tok_id)
  (offset:nat)
  (acc:option best_cand)
  : Lemma
      (requires
        offset + L.length suffix == L.length full /\
        (forall (k:nat). k < L.length suffix ==> L.index suffix k == L.index full (offset + k)) /\
        (match acc with
         | None ->
           (forall (j:nat{j < offset /\ j + 1 < L.length full}).
              None? (oracle (L.index full j) (L.index full (j + 1))))
         | Some c ->
           c.bc_idx < offset /\
           c.bc_idx + 1 < L.length full /\
           oracle (L.index full c.bc_idx) (L.index full (c.bc_idx + 1)) == Some (c.bc_rank, c.bc_tok) /\
           (forall (j:nat{j < offset /\ j + 1 < L.length full}).
              (match oracle (L.index full j) (L.index full (j + 1)) with
               | None -> True
               | Some (rj, _) -> prio_le c.bc_rank c.bc_idx rj j == true))))
      (ensures (
        match find_best_pair_aux oracle suffix offset acc with
        | None ->
          (forall (j:nat{j + 1 < L.length full}).
             None? (oracle (L.index full j) (L.index full (j + 1))))
        | Some c -> is_best_in oracle full c))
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
      lemma_find_best_characterization oracle full tail (offset + 1) next_acc

(* Subwindow Inheritance Lemma: If the global best pair `c` of `full` falls inside a contiguous
   subwindow `win` starting at `w_off`, then `{c with bc_idx = c.bc_idx - w_off}` IS the exact
   result returned by `find_best_pair_aux oracle win 0 None`! *)
let lemma_global_best_inherited_by_subwindow
  (oracle:pair_oracle)
  (full:list tok_id)
  (win:list tok_id)
  (w_off:nat)
  (c:best_cand)
  : Lemma
      (requires
        is_best_in oracle full c /\
        w_off + L.length win <= L.length full /\
        (forall (k:nat{k < L.length win}). L.index win k == L.index full (w_off + k)) /\
        w_off <= c.bc_idx /\
        c.bc_idx + 1 < w_off + L.length win)
      (ensures
        find_best_pair_aux oracle win 0 None ==
        Some ({ bc_idx = c.bc_idx - w_off; bc_rank = c.bc_rank; bc_tok = c.bc_tok }))
  = let c_win = { bc_idx = c.bc_idx - w_off; bc_rank = c.bc_rank; bc_tok = c.bc_tok } in
    assert (L.index win c_win.bc_idx == L.index full c.bc_idx);
    assert (L.index win (c_win.bc_idx + 1) == L.index full (c.bc_idx + 1));
    let check_j (j:nat{j + 1 < L.length win})
      : Lemma (
          match oracle (L.index win j) (L.index win (j + 1)) with
          | None -> True
          | Some (rj, _) -> prio_le c_win.bc_rank c_win.bc_idx rj j == true)
      = assert (L.index win j == L.index full (w_off + j));
        assert (L.index win (j + 1) == L.index full (w_off + j + 1))
    in
    FStar.Classical.forall_intro check_j;
    assert (is_best_in oracle win c_win);
    lemma_find_best_characterization oracle win win 0 None;
    match find_best_pair_aux oracle win 0 None with
    | None -> ()
    | Some c2 -> lemma_is_best_unique oracle win c_win c2

(* Merge inside left or right part of `L.append a b` *)
let rec lemma_merge_at_append_left
  (a b:list tok_id)
  (idx:nat{idx + 1 < L.length a})
  (tm:tok_id)
  : Lemma
      (ensures
        idx + 1 < L.length (L.append a b) /\
        merge_at (L.append a b) idx tm == L.append (merge_at a idx tm) b)
      (decreases idx)
  = LP.append_length a b;
    match a with
    | x :: y :: rest ->
      if idx = 0 then ()
      else lemma_merge_at_append_left (y :: rest) b (idx - 1) tm

let rec lemma_merge_at_append_right
  (a b:list tok_id)
  (idx:nat{idx + 1 < L.length b})
  (tm:tok_id)
  : Lemma
      (ensures
        L.length a + idx + 1 < L.length (L.append a b) /\
        merge_at (L.append a b) (L.length a + idx) tm == L.append a (merge_at b idx tm))
      (decreases a)
  = LP.append_length a b;
    match a with
    | [] -> ()
    | [x] ->
      let y :: _ = b in
      assert (L.append [x] b == x :: y :: L.tl b)
    | x :: y :: rest ->
      lemma_merge_at_append_right (y :: rest) b idx tm

(* Two-Segment Local-to-Global Stuttering Bisimulation Theorem (`[T_0, T_1, T_2]` building block &
   arbitrary `m`-segment induction): Let `segs` be non-empty token segments corresponding to `targets`.
   We prove the general `m`-segment theorem directly by induction on `L.length (L.flatten segs)`! *)

let rec flatten_toks (segs:list (list tok_id)) : Tot (list tok_id) (decreases segs) =
  match segs with
  | [] -> []
  | s :: rest -> L.append s (flatten_toks rest)

let rec all_segs_valid (v:vocab_fn) (segs:list (list tok_id)) (targets:list tok_id) : Tot prop (decreases segs) =
  match segs, targets with
  | [], [] -> True
  | s :: srest, t :: trest ->
    Cons? s /\
    Some? (v t) /\
    spec_decode_tokens v s == v t /\
    all_segs_valid v srest trest
  | _, _ -> False

let rec all_adjacent_windows_reduce
  (v:vocab_fn)
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (segs:list (list tok_id))
  (targets:list tok_id)
  : Tot prop (decreases segs)
  = match segs, targets with
    | [], [] -> True
    | [s], [t] -> spec_bpe_merge_loop v oracle s == [t]
    | [s1; s2], [t1; t2] -> spec_bpe_merge_loop v oracle (L.append s1 s2) == [t1; t2]
    | s1 :: s2 :: srest, t1 :: t2 :: trest ->
      spec_bpe_merge_loop v oracle (L.append s1 s2) == [t1; t2] /\
      all_adjacent_windows_reduce v oracle (s2 :: srest) (t2 :: trest)
    | _, _ -> False

let lemma_two_toks_has_cut (v:vocab_fn) (t1 t2:tok_id)
  : Lemma
      (requires Some? (v t1))
      (ensures (
        let Some b1 = v t1 in
        has_byte_cut v [t1; t2] (L.length b1) == true))
  = ()

let rec seg_prefix_offset
  (segs:list (list tok_id))
  (k:nat{k < L.length segs})
  : Tot nat (decreases k)
  = match segs with
    | s0 :: tl ->
      if k = 0 then 0
      else L.length s0 + seg_prefix_offset tl (k - 1)

let rec lemma_subwindow_of_flatten
  (segs:list (list tok_id))
  (k:nat)
  : Pure (nat & list tok_id)
      (requires k + 1 < L.length segs)
      (ensures fun (off, win) ->
        off == seg_prefix_offset segs k /\
        win == L.append (L.index segs k) (L.index segs (k + 1)) /\
        off + L.length win <= L.length (flatten_toks segs) /\
        (forall (i:nat{i < L.length win}).
           L.index win i == L.index (flatten_toks segs) (off + i)))
      (decreases k)
  = match segs with
    | s0 :: s1 :: srest ->
      if k = 0 then (
        let win = L.append s0 s1 in
        let tail = flatten_toks srest in
        LP.append_assoc s0 s1 tail;
        assert (flatten_toks segs == L.append win tail);
        LP.append_length win tail;
        let idx_lem (i:nat{i < L.length win})
          : Lemma (L.index win i == L.index (L.append win tail) i)
          = lemma_index_app1 win tail i
        in
        FStar.Classical.forall_intro idx_lem;
        (0, win)
      ) else (
        let (sub_off, win) = lemma_subwindow_of_flatten (s1 :: srest) (k - 1) in
        let rest_flat = flatten_toks (s1 :: srest) in
        LP.append_length s0 rest_flat;
        let idx_lem (i:nat{i < L.length win})
          : Lemma (L.index win i == L.index (L.append s0 rest_flat) (L.length s0 + sub_off + i))
          = assert (L.index win i == L.index rest_flat (sub_off + i));
            lemma_index_app2 s0 rest_flat (L.length s0 + sub_off + i)
        in
        FStar.Classical.forall_intro idx_lem;
        (L.length s0 + sub_off, win)
      )

let rec lemma_no_merges_in_any_window
  (v:vocab_fn)
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (segs:list (list tok_id))
  (targets:list tok_id)
  : Lemma
      (requires
        all_segs_valid v segs targets /\
        all_adjacent_windows_reduce v oracle segs targets /\
        (forall (j:nat{j + 1 < L.length (flatten_toks segs)}).
           None? (oracle (L.index (flatten_toks segs) j) (L.index (flatten_toks segs) (j + 1)))))
      (ensures flatten_toks segs == targets)
      (decreases segs)
  = match segs, targets with
    | [], [] -> ()
    | [s], [t] ->
      LP.append_l_nil s;
      assert (flatten_toks [s] == s);
      lemma_find_best_characterization oracle s s 0 None;
      assert (None? (find_best_pair_aux oracle s 0 None));
      assert (spec_bpe_merge_loop v oracle s == s)
    | s1 :: s2 :: srest, t1 :: t2 :: trest ->
      let (off0, win0) = lemma_subwindow_of_flatten segs 0 in
      assert (off0 == 0 /\ win0 == L.append s1 s2);
      let no_win0 (j:nat{j + 1 < L.length win0})
        : Lemma (None? (oracle (L.index win0 j) (L.index win0 (j + 1))))
        = assert (L.index win0 j == L.index (flatten_toks segs) j);
          assert (L.index win0 (j + 1) == L.index (flatten_toks segs) (j + 1))
      in
      FStar.Classical.forall_intro no_win0;
      lemma_find_best_characterization oracle win0 win0 0 None;
      assert (None? (find_best_pair_aux oracle win0 0 None));
      assert (spec_bpe_merge_loop v oracle win0 == win0);
      assert (L.append s1 s2 == [t1; t2]);
      LP.append_length s1 s2;
      assert (L.length s1 >= 1 /\ L.length s2 >= 1);
      assert (L.length s1 == 1 /\ L.length s2 == 1);
      let [x1] = s1 in
      let [x2] = s2 in
      assert ([x1; x2] == [t1; t2]);
      assert (s1 == [t1] /\ s2 == [t2]);
      if Nil? srest then (
        let [] = trest in
        ()
      ) else (
        let tail_flat = flatten_toks (s2 :: srest) in
        LP.append_length s1 tail_flat;
        let no_tail (j:nat{j + 1 < L.length tail_flat})
          : Lemma (None? (oracle (L.index tail_flat j) (L.index tail_flat (j + 1))))
          = lemma_index_app2 s1 tail_flat (1 + j);
            lemma_index_app2 s1 tail_flat (1 + j + 1)
        in
        FStar.Classical.forall_intro no_tail;
        lemma_no_merges_in_any_window v oracle (s2 :: srest) (t2 :: trest)
      )

let rec replace_seg_at
  (segs:list (list tok_id))
  (k:nat{k < L.length segs})
  (new_s:list tok_id)
  : Pure (list (list tok_id))
      (requires True)
      (ensures fun res ->
        L.length res == L.length segs /\
        (forall (i:nat{i < L.length segs}).
           L.index res i == (if i = k then new_s else L.index segs i)))
      (decreases k)
  = match segs with
    | hd :: tl ->
      if k = 0 then (
        let res = new_s :: tl in
        let pf (i:nat{i < L.length segs})
          : Lemma (L.index res i == (if i = 0 then new_s else L.index segs i))
          = if i = 0 then ()
            else assert (L.index res i == L.index tl (i - 1) /\ L.index segs i == L.index tl (i - 1))
        in
        FStar.Classical.forall_intro pf;
        res
      ) else (
        let sub = replace_seg_at tl (k - 1) new_s in
        let res = hd :: sub in
        let pf (i:nat{i < L.length segs})
          : Lemma (L.index res i == (if i = k then new_s else L.index segs i))
          = if i = 0 then ()
            else (
              assert (L.index res i == L.index sub (i - 1));
              assert (L.index segs i == L.index tl (i - 1))
            )
        in
        FStar.Classical.forall_intro pf;
        res
      )

let rec locate_seg_offset
  (segs:list (list tok_id))
  (g_idx:nat)
  : Pure (nat & nat & nat)
      (requires (
        (forall (i:nat{i < L.length segs}). Cons? (L.index segs i)) /\
        g_idx + 1 < L.length (flatten_toks segs)))
      (ensures fun (k, seg_off, rel_idx) ->
        k < L.length segs /\
        g_idx == seg_off + rel_idx /\
        rel_idx < L.length (L.index segs k) /\
        (rel_idx == L.length (L.index segs k) - 1 ==> k + 1 < L.length segs) /\
        (k > 0 ==> seg_off >= L.length (L.index segs (k - 1))))
      (decreases segs)
  = match segs with
    | [s0] ->
      LP.append_l_nil s0;
      (0, 0, g_idx)
    | s0 :: s1 :: srest ->
      let rest_flat = flatten_toks (s1 :: srest) in
      LP.append_length s0 rest_flat;
      if g_idx < L.length s0 then
        (0, 0, g_idx)
      else (
        let tail_segs = s1 :: srest in
        let pf (i:nat{i < L.length tail_segs})
          : Lemma (Cons? (L.index tail_segs i))
          = assert (L.index tail_segs i == L.index segs (1 + i))
        in
        FStar.Classical.forall_intro pf;
        let (k_sub, off_sub, rel) = locate_seg_offset tail_segs (g_idx - L.length s0) in
        (1 + k_sub, L.length s0 + off_sub, rel)
      )

let rec lemma_seg_prefix_offset
  (segs:list (list tok_id))
  (k:nat{k < L.length segs})
  : Pure nat
      (requires True)
      (ensures fun off ->
        off == seg_prefix_offset segs k /\
        off + L.length (L.index segs k) <= L.length (flatten_toks segs) /\
        (k + 1 < L.length segs ==>
           (let (w_off, _) = lemma_subwindow_of_flatten segs k in w_off == off)) /\
        (k > 0 ==>
           (let (w_prev_off, _) = lemma_subwindow_of_flatten segs (k - 1) in
            w_prev_off + L.length (L.index segs (k - 1)) == off)))
      (decreases k)
  = match segs with
    | s0 :: tl ->
      LP.append_length s0 (flatten_toks tl);
      if k = 0 then (
        (if k + 1 < L.length segs then let _ = lemma_subwindow_of_flatten segs 0 in () else ());
        0
      ) else (
        let sub = lemma_seg_prefix_offset tl (k - 1) in
        let _ = lemma_subwindow_of_flatten segs (k - 1) in
        (if k + 1 < L.length segs then let _ = lemma_subwindow_of_flatten segs k in () else ());
        L.length s0 + sub
      )

let rec lemma_merge_flatten_at_seg
  (segs:list (list tok_id))
  (k:nat{k < L.length segs})
  (rel_idx:nat{rel_idx + 1 < L.length (L.index segs k)})
  (tm:tok_id)
  : Lemma
      (ensures (
        let off = lemma_seg_prefix_offset segs k in
        let new_sk = merge_at (L.index segs k) rel_idx tm in
        off + rel_idx + 1 < L.length (flatten_toks segs) /\
        merge_at (flatten_toks segs) (off + rel_idx) tm ==
        flatten_toks (replace_seg_at segs k new_sk)))
      (decreases k)
  = match segs with
    | s0 :: tl ->
      let rest_flat = flatten_toks tl in
      LP.append_length s0 rest_flat;
      if k = 0 then
        lemma_merge_at_append_left s0 rest_flat rel_idx tm
      else (
        lemma_merge_flatten_at_seg tl (k - 1) rel_idx tm;
        let sub_off = lemma_seg_prefix_offset tl (k - 1) in
        lemma_merge_at_append_right s0 rest_flat (sub_off + rel_idx) tm
      )

let rec lemma_segs_valid_cons
  (v:vocab_fn)
  (segs:list (list tok_id))
  (targets:list tok_id)
  (i:nat)
  : Lemma
      (requires all_segs_valid v segs targets /\ i < L.length segs)
      (ensures
        L.length segs == L.length targets /\
        Cons? (L.index segs i) /\
        Some? (v (L.index targets i)) /\
        spec_decode_tokens v (L.index segs i) == v (L.index targets i))
      (decreases i)
  = match segs, targets with
    | s :: sr, t :: tr ->
      if i = 0 then (
        let rec len_eq (a:list (list tok_id)) (b:list tok_id)
          : Lemma (requires all_segs_valid v a b)
                  (ensures L.length a == L.length b)
                  (decreases a)
          = match a, b with
            | [], [] -> ()
            | _ :: ar, _ :: br -> len_eq ar br
        in
        len_eq sr tr
      ) else
        lemma_segs_valid_cons v sr tr (i - 1)

let rec lemma_window_reduce_at
  (v:vocab_fn)
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (segs:list (list tok_id))
  (targets:list tok_id)
  (k:nat)
  : Lemma
      (requires
        L.length segs == L.length targets /\
        all_adjacent_windows_reduce v oracle segs targets /\
        k + 1 < L.length segs)
      (ensures
        spec_bpe_merge_loop v oracle (L.append (L.index segs k) (L.index segs (k + 1))) ==
        [L.index targets k; L.index targets (k + 1)])
      (decreases k)
  = match segs, targets with
    | s1 :: s2 :: sr, t1 :: t2 :: tr ->
      if k = 0 then ()
      else lemma_window_reduce_at v oracle (s2 :: sr) (t2 :: tr) (k - 1)

let rec lemma_build_adjacent_windows_reduce
  (v:vocab_fn)
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (segs:list (list tok_id))
  (targets:list tok_id)
  : Lemma
      (requires
        L.length segs == L.length targets /\
        (L.length segs == 1 ==> spec_bpe_merge_loop v oracle (L.hd segs) == [L.hd targets]) /\
        (forall (k:nat{k + 1 < L.length segs}).
           spec_bpe_merge_loop v oracle (L.append (L.index segs k) (L.index segs (k + 1))) ==
           [L.index targets k; L.index targets (k + 1)]))
      (ensures all_adjacent_windows_reduce v oracle segs targets)
      (decreases segs)
  = match segs, targets with
    | [], [] -> ()
    | [_], [_] -> ()
    | s1 :: s2 :: sr, t1 :: t2 :: tr ->
      let k0 : nat = 0 in
      assert (k0 + 1 < L.length segs);
      assert (L.index segs k0 == s1 /\ L.index segs (k0 + 1) == s2);
      assert (L.index targets k0 == t1 /\ L.index targets (k0 + 1) == t2);
      assert (spec_bpe_merge_loop v oracle (L.append s1 s2) == [t1; t2]);
      if Nil? sr then (
        let [] = tr in
        ()
      ) else (
        let tail_s = s2 :: sr in
        let tail_t = t2 :: tr in
        let sub_lem (k:nat{k + 1 < L.length tail_s})
          : Lemma (
              spec_bpe_merge_loop v oracle (L.append (L.index tail_s k) (L.index tail_s (k + 1))) ==
              [L.index tail_t k; L.index tail_t (k + 1)])
          = assert (L.index tail_s k == L.index segs (1 + k));
            assert (L.index tail_s (k + 1) == L.index segs (1 + k + 1));
            assert (L.index tail_t k == L.index targets (1 + k));
            assert (L.index tail_t (k + 1) == L.index targets (1 + k + 1))
        in
        FStar.Classical.forall_intro sub_lem;
        lemma_build_adjacent_windows_reduce v oracle tail_s tail_t
      )

let rec lemma_build_all_segs_valid
  (v:vocab_fn)
  (segs:list (list tok_id))
  (targets:list tok_id)
  : Lemma
      (requires
        L.length segs == L.length targets /\
        (forall (i:nat{i < L.length segs}).
           Cons? (L.index segs i) /\
           Some? (v (L.index targets i)) /\
           spec_decode_tokens v (L.index segs i) == v (L.index targets i)))
      (ensures all_segs_valid v segs targets)
      (decreases segs)
  = match segs, targets with
    | [], [] -> ()
    | s :: sr, t :: tr ->
      assert (Cons? (L.index segs 0) /\ Some? (v (L.index targets 0)) /\
              spec_decode_tokens v (L.index segs 0) == v (L.index targets 0));
      let sub_lem (i:nat{i < L.length sr})
        : Lemma (Cons? (L.index sr i) /\ Some? (v (L.index tr i)) /\
                 spec_decode_tokens v (L.index sr i) == v (L.index tr i))
        = assert (L.index sr i == L.index segs (1 + i));
          assert (L.index tr i == L.index targets (1 + i))
      in
      FStar.Classical.forall_intro sub_lem;
      lemma_build_all_segs_valid v sr tr

let rec lemma_locate_matches_prefix_offset
  (segs:list (list tok_id))
  (g_idx:nat)
  : Lemma
      (requires
        (forall (i:nat{i < L.length segs}). Cons? (L.index segs i)) /\
        g_idx + 1 < L.length (flatten_toks segs))
      (ensures (
        let (k, seg_off, _) = locate_seg_offset segs g_idx in
        seg_off == lemma_seg_prefix_offset segs k))
      (decreases segs)
  = match segs with
    | [_] -> ()
    | s0 :: s1 :: srest ->
      if g_idx < L.length s0 then ()
      else (
        let tail_segs = s1 :: srest in
        let pf (i:nat{i < L.length tail_segs})
          : Lemma (Cons? (L.index tail_segs i))
          = assert (L.index tail_segs i == L.index segs (1 + i))
        in
        FStar.Classical.forall_intro pf;
        LP.append_length s0 (flatten_toks tail_segs);
        lemma_locate_matches_prefix_offset tail_segs (g_idx - L.length s0)
      )

#push-options "--z3rlimit 50"
let lemma_cross_merge_impossible
  (v:vocab_fn{positive_token_lengths v})
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (segs:list (list tok_id))
  (targets:list tok_id)
  (c:best_cand)
  (k:nat)
  (seg_off:nat)
  : Lemma
      (requires
        all_segs_valid v segs targets /\
        all_adjacent_windows_reduce v oracle segs targets /\
        is_best_in oracle (flatten_toks segs) c /\
        k + 1 < L.length segs /\
        seg_off == seg_prefix_offset segs k /\
        Cons? (L.index segs k) /\
        c.bc_idx == seg_off + (L.length (L.index segs k) - 1))
      (ensures False)
  = let flat = flatten_toks segs in
    lemma_segs_valid_cons v segs targets k;
    lemma_segs_valid_cons v segs targets (k + 1);
    lemma_window_reduce_at v oracle segs targets k;
    let sk = L.index segs k in
    let sk1 = L.index segs (k + 1) in
    let tk = L.index targets k in
    let tk1 = L.index targets (k + 1) in
    let (w_off, win) = lemma_subwindow_of_flatten segs k in
    assert (w_off == seg_off /\ win == L.append sk sk1);
    LP.append_length sk sk1;
    assert (L.length sk1 >= 1);
    assert (w_off <= c.bc_idx /\ c.bc_idx + 1 < w_off + L.length win);
    lemma_global_best_inherited_by_subwindow oracle flat win w_off c;
    lemma_find_best_sound v oracle win win 0 None;
    let w_merged = merge_at win (L.length sk - 1) c.bc_tok in
    assert (spec_bpe_merge_loop v oracle win == spec_bpe_merge_loop v oracle w_merged);
    lemma_cross_merge_destroys_cut v sk sk1 c.bc_tok;
    let Some b_tk = v tk in
    assert (spec_decode_tokens v sk == Some b_tk);
    lemma_merge_loop_cannot_create_cut v oracle w_merged (L.length b_tk);
    lemma_two_toks_has_cut v tk tk1

let lemma_internal_pair_valid_rule
  (v:vocab_fn)
  (segs:list (list tok_id))
  (k:nat{k < L.length segs})
  (rel_idx:nat{rel_idx + 1 < L.length (L.index segs k)})
  (tm:tok_id)
  : Lemma
      (requires (
        let flat = flatten_toks segs in
        let off = seg_prefix_offset segs k in
        off + rel_idx + 1 < L.length flat /\
        valid_merge_rule v (L.index flat (off + rel_idx)) (L.index flat (off + rel_idx + 1)) tm))
      (ensures
        valid_merge_rule v (L.index (L.index segs k) rel_idx) (L.index (L.index segs k) (rel_idx + 1)) tm)
  = let flat = flatten_toks segs in
    let sk = L.index segs k in
    if k + 1 < L.length segs then (
      let (wo, _) = lemma_subwindow_of_flatten segs k in
      lemma_index_app1 sk (L.index segs (k + 1)) rel_idx;
      lemma_index_app1 sk (L.index segs (k + 1)) (rel_idx + 1);
      assert (L.index flat (wo + rel_idx) == L.index sk rel_idx);
      assert (L.index flat (wo + rel_idx + 1) == L.index sk (rel_idx + 1))
    ) else if k > 0 then (
      let (wo, _) = lemma_subwindow_of_flatten segs (k - 1) in
      let sk_prev = L.index segs (k - 1) in
      let _ = lemma_seg_prefix_offset segs k in
      lemma_index_app2 sk_prev sk (L.length sk_prev + rel_idx);
      lemma_index_app2 sk_prev sk (L.length sk_prev + rel_idx + 1);
      assert (L.index flat (wo + L.length sk_prev + rel_idx) == L.index sk rel_idx);
      assert (L.index flat (wo + L.length sk_prev + rel_idx + 1) == L.index sk (rel_idx + 1))
    ) else (
      let [s_only] = segs in
      LP.append_l_nil s_only;
      assert (flat == sk)
    )

let rec lemma_local_windows_imply_global_bpe
  (v:vocab_fn{positive_token_lengths v})
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (segs:list (list tok_id))
  (targets:list tok_id)
  : Lemma
      (requires
        all_segs_valid v segs targets /\
        all_adjacent_windows_reduce v oracle segs targets)
      (ensures
        spec_bpe_merge_loop v oracle (flatten_toks segs) == targets)
      (decreases (L.length (flatten_toks segs)))
  = let flat = flatten_toks segs in
    lemma_find_best_sound v oracle flat flat 0 None;
    lemma_find_best_characterization oracle flat flat 0 None;
    match find_best_pair_aux oracle flat 0 None with
    | None ->
      lemma_no_merges_in_any_window v oracle segs targets
    | Some c ->
      let cons_lem (i:nat{i < L.length segs})
        : Lemma (Cons? (L.index segs i))
        = lemma_segs_valid_cons v segs targets i
      in
      FStar.Classical.forall_intro cons_lem;
      let (k, seg_off, rel_idx) = locate_seg_offset segs c.bc_idx in
      lemma_locate_matches_prefix_offset segs c.bc_idx;
      let _ = lemma_seg_prefix_offset segs k in
      lemma_segs_valid_cons v segs targets k;
      let sk = L.index segs k in
      if rel_idx = L.length sk - 1 then
        lemma_cross_merge_impossible v oracle segs targets c k seg_off
      else (
        assert (rel_idx + 1 < L.length sk);
        lemma_internal_pair_valid_rule v segs k rel_idx c.bc_tok;
        lemma_merge_at_preserves_decode v sk rel_idx c.bc_tok;
        let sk_new = merge_at sk rel_idx c.bc_tok in
        assert (Cons? sk_new);
        let segs_new = replace_seg_at segs k sk_new in
        lemma_merge_flatten_at_seg segs k rel_idx c.bc_tok;
        let flat_new = merge_at flat c.bc_idx c.bc_tok in
        assert (flat_new == flatten_toks segs_new);

        let valid_each (i:nat{i < L.length segs_new})
          : Lemma (Cons? (L.index segs_new i) /\
                   Some? (v (L.index targets i)) /\
                   spec_decode_tokens v (L.index segs_new i) == v (L.index targets i))
          = lemma_segs_valid_cons v segs targets i
        in
        FStar.Classical.forall_intro valid_each;
        lemma_build_all_segs_valid v segs_new targets;

        (if L.length segs = 1 then (
           let [s_only] = segs in
           let [t_only] = targets in
           LP.append_l_nil s_only;
           LP.append_l_nil sk_new;
           assert (flat == s_only);
           assert (spec_bpe_merge_loop v oracle s_only == [t_only]);
           assert (spec_bpe_merge_loop v oracle sk_new == [t_only])
         ) else ());

        let win_each (j:nat{j + 1 < L.length segs_new})
          : Lemma (
              spec_bpe_merge_loop v oracle (L.append (L.index segs_new j) (L.index segs_new (j + 1))) ==
              [L.index targets j; L.index targets (j + 1)])
          = lemma_window_reduce_at v oracle segs targets j;
            if j = k then (
              let (wo, wn) = lemma_subwindow_of_flatten segs k in
              LP.append_length sk (L.index segs (k + 1));
              lemma_global_best_inherited_by_subwindow oracle flat wn wo c;
              lemma_find_best_sound v oracle wn wn 0 None;
              lemma_merge_at_append_left sk (L.index segs (k + 1)) rel_idx c.bc_tok
            ) else if j + 1 = k then (
              let (wo, wn) = lemma_subwindow_of_flatten segs (k - 1) in
              let sprev = L.index segs (k - 1) in
              LP.append_length sprev sk;
              lemma_global_best_inherited_by_subwindow oracle flat wn wo c;
              lemma_find_best_sound v oracle wn wn 0 None;
              lemma_merge_at_append_right sprev sk rel_idx c.bc_tok
            ) else ()
        in
        FStar.Classical.forall_intro win_each;
        lemma_build_adjacent_windows_reduce v oracle segs_new targets;
        lemma_local_windows_imply_global_bpe v oracle segs_new targets
      )
#pop-options

let rec lemma_init_byte_tokens_append
  (bt:byte_tok_fn)
  (a b:list U8.t)
  : Lemma
      (ensures
        spec_init_byte_tokens bt (L.append a b) ==
        L.append (spec_init_byte_tokens bt a) (spec_init_byte_tokens bt b))
      (decreases a)
  = match a with
    | [] -> ()
    | _ :: tl -> lemma_init_byte_tokens_append bt tl b

let rec build_byte_segs_for_targets
  (v:vocab_fn)
  (bt:byte_tok_fn{valid_byte_vocab v bt})
  (targets:list tok_id)
  : Pure (list (list tok_id))
      (requires Some? (spec_decode_tokens v targets))
      (ensures fun segs ->
        L.length segs == L.length targets /\
        (let Some bs = spec_decode_tokens v targets in
         flatten_toks segs == spec_init_byte_tokens bt bs))
      (decreases targets)
  = match targets with
    | [] -> []
    | t :: tr ->
      let Some bt_bytes = v t in
      let Some rest_bytes = spec_decode_tokens v tr in
      let s0 = spec_init_byte_tokens bt bt_bytes in
      let srest = build_byte_segs_for_targets v bt tr in
      lemma_init_byte_tokens_append bt bt_bytes rest_bytes;
      s0 :: srest

let rec lemma_byte_segs_valid
  (v:vocab_fn{positive_token_lengths v})
  (bt:byte_tok_fn{valid_byte_vocab v bt})
  (targets:list tok_id)
  : Lemma
      (requires Some? (spec_decode_tokens v targets))
      (ensures all_segs_valid v (build_byte_segs_for_targets v bt targets) targets)
      (decreases targets)
  = match targets with
    | [] -> ()
    | t :: tr ->
      let Some bt_bytes = v t in
      lemma_init_decode_roundtrip v bt bt_bytes;
      assert (Cons? bt_bytes);
      assert (Cons? (spec_init_byte_tokens bt bt_bytes));
      lemma_byte_segs_valid v bt tr

let rec lemma_byte_segs_index
  (v:vocab_fn)
  (bt:byte_tok_fn{valid_byte_vocab v bt})
  (targets:list tok_id)
  (i:nat{i < L.length targets})
  : Lemma
      (requires Some? (spec_decode_tokens v targets))
      (ensures (
        Some? (v (L.index targets i)) /\
        (let Some bi = v (L.index targets i) in
         L.index (build_byte_segs_for_targets v bt targets) i == spec_init_byte_tokens bt bi)))
      (decreases i)
  = match targets with
    | t :: tr ->
      if i = 0 then ()
      else lemma_byte_segs_index v bt tr (i - 1)

(* Top-Level Pair-Verified Byte-Level BPE Theorem:
   Covers BOTH Pair-Verified Linear Backtracking BPE and Seam-Verified Multi-Thread Single-Piece BPE!
   Whenever `targets` decodes to `bs`, and every adjacent pair `(T_k, T_{k+1})` in `targets`
   satisfies `spec_bpe_encode_piece (bytes(T_k) ++ bytes(T_{k+1})) == [T_k; T_{k+1}]`
   (with `spec_bpe_encode_piece bs == [T_0]` in the 1-token case),
   global greedy BPE `spec_bpe_encode_piece v bt oracle bs` is guaranteed equal to `targets`! *)
let theorem_pair_verified_bpe_encode_piece
  (v:vocab_fn{positive_token_lengths v})
  (bt:byte_tok_fn{valid_byte_vocab v bt})
  (oracle:pair_oracle{sound_pair_oracle v oracle})
  (bs:list U8.t)
  (targets:list tok_id)
  : Lemma
      (requires
        spec_decode_tokens v targets == Some bs /\
        (L.length targets == 1 ==> spec_bpe_encode_piece v bt oracle bs == targets) /\
        (forall (k:nat{k + 1 < L.length targets}).
           Some? (v (L.index targets k)) /\
           Some? (v (L.index targets (k + 1))) /\
           (let Some b1 = v (L.index targets k) in
            let Some b2 = v (L.index targets (k + 1)) in
            spec_bpe_encode_piece v bt oracle (L.append b1 b2) ==
            [L.index targets k; L.index targets (k + 1)])))
      (ensures
        spec_bpe_encode_piece v bt oracle bs == targets)
  = let segs = build_byte_segs_for_targets v bt targets in
    lemma_byte_segs_valid v bt targets;
    (if L.length targets = 1 then (
       let [t0] = targets in
       let Some b0 = v t0 in
       LP.append_l_nil b0;
       assert (bs == b0);
       assert (L.hd segs == spec_init_byte_tokens bt bs)
     ) else ());
    let win_lem (k:nat{k + 1 < L.length segs})
      : Lemma (
          spec_bpe_merge_loop v oracle (L.append (L.index segs k) (L.index segs (k + 1))) ==
          [L.index targets k; L.index targets (k + 1)])
      = lemma_byte_segs_index v bt targets k;
        lemma_byte_segs_index v bt targets (k + 1);
        let Some b1 = v (L.index targets k) in
        let Some b2 = v (L.index targets (k + 1)) in
        lemma_init_byte_tokens_append bt b1 b2
    in
    FStar.Classical.forall_intro win_lem;
    lemma_build_adjacent_windows_reduce v oracle segs targets;
    lemma_local_windows_imply_global_bpe v oracle segs targets
