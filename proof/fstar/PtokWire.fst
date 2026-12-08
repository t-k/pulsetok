module PtokWire
#lang-pulse

open Pulse.Lib.Pervasives
open Pulse.Lib.Array
module U8 = FStar.UInt8
module U32 = FStar.UInt32
module Size = FStar.SizeT
module Seq = FStar.Seq

(* --- 1. Pure RFC 3629 UTF-8 Single-Step Specification --- *)

let is_cont (b:nat) : bool = b >= 128 && b <= 191

let spec_utf8_step (s:Seq.seq U8.t) (pos:nat{pos < Seq.length s}) : option (nat & nat) =
  let rem = Seq.length s - pos in
  let b0 = U8.v (Seq.index s pos) in
  if b0 <= 127 then
    Some (b0, 1)
  else if b0 >= 194 && b0 <= 223 then (
    if rem < 2 then None
    else
      let b1 = U8.v (Seq.index s (pos + 1)) in
      if is_cont b1 then
        Some ((b0 - 192) * 64 + (b1 - 128), 2)
      else None
  ) else if b0 >= 224 && b0 <= 239 then (
    if rem < 3 then None
    else
      let b1 = U8.v (Seq.index s (pos + 1)) in
      let b2 = U8.v (Seq.index s (pos + 2)) in
      if not (is_cont b1 && is_cont b2) then None
      else if b0 = 224 && b1 < 160 then None
      else if b0 = 237 && b1 >= 160 then None
      else
        Some ((b0 - 224) * 4096 + (b1 - 128) * 64 + (b2 - 128), 3)
  ) else if b0 >= 240 && b0 <= 244 then (
    if rem < 4 then None
    else
      let b1 = U8.v (Seq.index s (pos + 1)) in
      let b2 = U8.v (Seq.index s (pos + 2)) in
      let b3 = U8.v (Seq.index s (pos + 3)) in
      if not (is_cont b1 && is_cont b2 && is_cont b3) then None
      else if b0 = 240 && b1 < 144 then None
      else if b0 = 244 && b1 > 143 then None
      else
        Some ((b0 - 240) * 262144 + (b1 - 128) * 4096 + (b2 - 128) * 64 + (b3 - 128), 4)
  ) else
    None

let lemma_spec_utf8_step_bounds (s:Seq.seq U8.t) (pos:nat{pos < Seq.length s})
  : Lemma (ensures (
      match spec_utf8_step s pos with
      | None -> True
      | Some (cp, step) ->
        step >= 1 /\ step <= 4 /\
        pos + step <= Seq.length s /\
        cp <= 1114111 /\
        (cp < 55296 \/ cp > 57343) /\
        (step == 1 <==> cp <= 127) /\
        (step == 2 <==> (cp >= 128 /\ cp <= 2047)) /\
        (step == 3 <==> (cp >= 2048 /\ cp <= 65535)) /\
        (step == 4 <==> (cp >= 65536 /\ cp <= 1114111))))
  = ()

fn utf8_decode_step
  (buf:array U8.t)
  (#s:FStar.Ghost.erased (Seq.seq U8.t))
  (size:U32.t{U32.v size == Seq.length s})
  (pos:U32.t{U32.v pos < U32.v size})
  (out_cp:ref U32.t)
  (#p:perm)
  (#old_cp:FStar.Ghost.erased U32.t)
  requires
    pts_to buf #p s **
    pts_to out_cp old_cp
  returns step:U8.t
  ensures exists* (cp_v:U32.t).
    pts_to buf #p s **
    pts_to out_cp cp_v **
    pure (
      (step == 0uy <==> (spec_utf8_step s (U32.v pos) == None /\ cp_v == 0ul)) /\
      (U8.v step > 0 ==>
        U8.v step <= 4 /\
        U32.v pos + U8.v step <= Seq.length s /\
        spec_utf8_step s (U32.v pos) == Some (U32.v cp_v, U8.v step) /\
        U32.v cp_v <= 1114111 /\
        (U32.v cp_v < 55296 \/ U32.v cp_v > 57343) /\
        (U8.v step == 1 <==> U32.v cp_v <= 127) /\
        (U8.v step == 2 <==> (U32.v cp_v >= 128 /\ U32.v cp_v <= 2047)) /\
        (U8.v step == 3 <==> (U32.v cp_v >= 2048 /\ U32.v cp_v <= 65535)) /\
        (U8.v step == 4 <==> (U32.v cp_v >= 65536 /\ U32.v cp_v <= 1114111))))
{
  pts_to_len buf #p #s;
  lemma_spec_utf8_step_bounds s (U32.v pos);
  let rem = U32.sub size pos;
  let b0 = buf.(Size.uint32_to_sizet pos);
  if (U8.lte b0 127uy) {
    out_cp := FStar.Int.Cast.uint8_to_uint32 b0;
    1uy
  } else if (U8.lt b0 194uy) {
    out_cp := 0ul;
    0uy
  } else if (U8.lte b0 223uy) {
    if (U32.lt rem 2ul) {
      out_cp := 0ul;
      0uy
    } else {
      let b1 = buf.(Size.uint32_to_sizet (U32.add pos 1ul));
      if (U8.gte b1 128uy && U8.lte b1 191uy) {
        let w0 = FStar.Int.Cast.uint8_to_uint32 b0;
        let w1 = FStar.Int.Cast.uint8_to_uint32 b1;
        out_cp := U32.add (U32.mul (U32.sub w0 192ul) 64ul) (U32.sub w1 128ul);
        2uy
      } else {
        out_cp := 0ul;
        0uy
      }
    }
  } else if (U8.lte b0 239uy) {
    if (U32.lt rem 3ul) {
      out_cp := 0ul;
      0uy
    } else {
      let b1 = buf.(Size.uint32_to_sizet (U32.add pos 1ul));
      let b2 = buf.(Size.uint32_to_sizet (U32.add pos 2ul));
      let cont_ok = (U8.gte b1 128uy && U8.lte b1 191uy && U8.gte b2 128uy && U8.lte b2 191uy);
      if (not cont_ok) {
        out_cp := 0ul;
        0uy
      } else if (b0 = 224uy && U8.lt b1 160uy) {
        out_cp := 0ul;
        0uy
      } else if (b0 = 237uy && U8.gte b1 160uy) {
        out_cp := 0ul;
        0uy
      } else {
        let w0 = FStar.Int.Cast.uint8_to_uint32 b0;
        let w1 = FStar.Int.Cast.uint8_to_uint32 b1;
        let w2 = FStar.Int.Cast.uint8_to_uint32 b2;
        out_cp := U32.add (U32.add (U32.mul (U32.sub w0 224ul) 4096ul)
                                   (U32.mul (U32.sub w1 128ul) 64ul))
                          (U32.sub w2 128ul);
        3uy
      }
    }
  } else if (U8.lte b0 244uy) {
    if (U32.lt rem 4ul) {
      out_cp := 0ul;
      0uy
    } else {
      let b1 = buf.(Size.uint32_to_sizet (U32.add pos 1ul));
      let b2 = buf.(Size.uint32_to_sizet (U32.add pos 2ul));
      let b3 = buf.(Size.uint32_to_sizet (U32.add pos 3ul));
      let cont_ok = (U8.gte b1 128uy && U8.lte b1 191uy &&
                     U8.gte b2 128uy && U8.lte b2 191uy &&
                     U8.gte b3 128uy && U8.lte b3 191uy);
      if (not cont_ok) {
        out_cp := 0ul;
        0uy
      } else if (b0 = 240uy && U8.lt b1 144uy) {
        out_cp := 0ul;
        0uy
      } else if (b0 = 244uy && U8.gt b1 143uy) {
        out_cp := 0ul;
        0uy
      } else {
        let w0 = FStar.Int.Cast.uint8_to_uint32 b0;
        let w1 = FStar.Int.Cast.uint8_to_uint32 b1;
        let w2 = FStar.Int.Cast.uint8_to_uint32 b2;
        let w3 = FStar.Int.Cast.uint8_to_uint32 b3;
        out_cp := U32.add (U32.add (U32.mul (U32.sub w0 240ul) 262144ul)
                                   (U32.mul (U32.sub w1 128ul) 4096ul))
                          (U32.add (U32.mul (U32.sub w2 128ul) 64ul)
                                   (U32.sub w3 128ul));
        4uy
      }
    }
  } else {
    out_cp := 0ul;
    0uy
  }
}

(* --- 2. RFC 4648 Standard Base64 Sextet Codec (for `.tiktoken` vocabulary lines) --- *)

let spec_b64std_enc (v:nat{v < 64}) : c:nat{c < 128} =
  if v < 26 then 65 + v
  else if v < 52 then 97 + (v - 26)
  else if v < 62 then 48 + (v - 52)
  else if v = 62 then 43
  else 47

let spec_b64std_dec (c:nat{c < 256}) : v:nat{v <= 63 \/ v == 255} =
  if c >= 65 && c <= 90 then c - 65
  else if c >= 97 && c <= 122 then c - 97 + 26
  else if c >= 48 && c <= 57 then c - 48 + 52
  else if c = 43 then 62
  else if c = 47 then 63
  else 255

let lemma_b64std_bijection (v:nat{v < 64})
  : Lemma (ensures spec_b64std_dec (spec_b64std_enc v) == v)
  = ()

let lemma_b64std_canonical (c:nat{c < 256})
  : Lemma (ensures (
      let v = spec_b64std_dec c in
      v < 64 ==> spec_b64std_enc v == c))
  = ()

fn b64std_decode_byte
  (c:U8.t)
  requires emp
  returns out:U8.t
  ensures pure (U8.v out == spec_b64std_dec (U8.v c))
{
  if (U8.gte c 65uy && U8.lte c 90uy) {
    U8.sub c 65uy
  } else if (U8.gte c 97uy && U8.lte c 122uy) {
    U8.add (U8.sub c 97uy) 26uy
  } else if (U8.gte c 48uy && U8.lte c 57uy) {
    U8.add (U8.sub c 48uy) 52uy
  } else if (c = 43uy) {
    62uy
  } else if (c = 47uy) {
    63uy
  } else {
    255uy
  }
}

(* --- 3. Verified Subslice Equality (`slice_memeq`) --- *)

let subslice_prefix_eq
  (sa sb:Seq.seq U8.t)
  (oa:nat)
  (ob:nat)
  (n:nat{oa + n <= Seq.length sa /\ ob + n <= Seq.length sb})
  : prop =
  forall (k:nat). k < n ==> Seq.index sa (oa + k) == Seq.index sb (ob + k)

let lemma_subslice_eq_iff
  (sa sb:Seq.seq U8.t)
  (oa:nat)
  (ob:nat)
  (len:nat{oa + len <= Seq.length sa /\ ob + len <= Seq.length sb})
  : Lemma (ensures (
      subslice_prefix_eq sa sb oa ob len <==>
      Seq.equal (Seq.slice sa oa (oa + len)) (Seq.slice sb ob (ob + len))))
  = let fwd ()
      : Lemma
          (requires subslice_prefix_eq sa sb oa ob len)
          (ensures Seq.equal (Seq.slice sa oa (oa + len)) (Seq.slice sb ob (ob + len)))
      = let aux (k:nat{k < len})
          : Lemma (Seq.index (Seq.slice sa oa (oa + len)) k == Seq.index (Seq.slice sb ob (ob + len)) k)
          = Seq.lemma_index_slice sa oa (oa + len) k;
            Seq.lemma_index_slice sb ob (ob + len) k
        in
        FStar.Classical.forall_intro aux
    in
    let bwd ()
      : Lemma
          (requires Seq.equal (Seq.slice sa oa (oa + len)) (Seq.slice sb ob (ob + len)))
          (ensures subslice_prefix_eq sa sb oa ob len)
      = let aux (k:nat{k < len})
          : Lemma (Seq.index sa (oa + k) == Seq.index sb (ob + k))
          = Seq.lemma_index_slice sa oa (oa + len) k;
            Seq.lemma_index_slice sb ob (ob + len) k
        in
        FStar.Classical.forall_intro aux
    in
    FStar.Classical.move_requires fwd ();
    FStar.Classical.move_requires bwd ()

fn rec slice_memeq_step
  (a:array U8.t)
  (b:array U8.t)
  (#sa:FStar.Ghost.erased (Seq.seq U8.t))
  (#sb:FStar.Ghost.erased (Seq.seq U8.t))
  (off_a:U32.t)
  (off_b:U32.t)
  (len:U32.t{
    U32.v off_a + U32.v len <= Seq.length sa /\
    U32.v off_b + U32.v len <= Seq.length sb /\
    U32.v off_a + U32.v len <= 4294967295 /\
    U32.v off_b + U32.v len <= 4294967295})
  (idx:U32.t{U32.v idx <= U32.v len})
  (#pa:perm)
  (#pb:perm)
  requires
    pts_to a #pa sa **
    pts_to b #pb sb **
    pure (subslice_prefix_eq sa sb (U32.v off_a) (U32.v off_b) (U32.v idx))
  returns eq:bool
  ensures
    pts_to a #pa sa **
    pts_to b #pb sb **
    pure (eq <==> subslice_prefix_eq sa sb (U32.v off_a) (U32.v off_b) (U32.v len))
  decreases (U32.v len - U32.v idx)
{
  pts_to_len a #pa #sa;
  pts_to_len b #pb #sb;
  if (idx = len) {
    true
  } else {
    let xa = a.(Size.uint32_to_sizet (U32.add off_a idx));
    let xb = b.(Size.uint32_to_sizet (U32.add off_b idx));
    if (xa = xb) {
      slice_memeq_step a b off_a off_b len (U32.add idx 1ul)
    } else {
      false
    }
  }
}

fn slice_memeq
  (a:array U8.t)
  (b:array U8.t)
  (#sa:FStar.Ghost.erased (Seq.seq U8.t))
  (#sb:FStar.Ghost.erased (Seq.seq U8.t))
  (off_a:U32.t)
  (off_b:U32.t)
  (len:U32.t{
    U32.v off_a + U32.v len <= Seq.length sa /\
    U32.v off_b + U32.v len <= Seq.length sb /\
    U32.v off_a + U32.v len <= 4294967295 /\
    U32.v off_b + U32.v len <= 4294967295})
  (#pa:perm)
  (#pb:perm)
  requires
    pts_to a #pa sa **
    pts_to b #pb sb
  returns eq:bool
  ensures
    pts_to a #pa sa **
    pts_to b #pb sb **
    pure (eq <==>
      Seq.equal
        (Seq.slice sa (U32.v off_a) (U32.v off_a + U32.v len))
        (Seq.slice sb (U32.v off_b) (U32.v off_b + U32.v len)))
{
  lemma_subslice_eq_iff sa sb (U32.v off_a) (U32.v off_b) (U32.v len);
  slice_memeq_step a b off_a off_b len 0ul
}

(* --- 4. Phase 2: GPT-2 `ByteLevel` 256-Byte <-> Unicode Bijection & `<0xXX>` Token Codec --- *)

let spec_gpt2_byte_to_cp (b:nat{b < 256}) : cp:nat{cp >= 33 /\ cp <= 323} =
  if b <= 32 then 256 + b
  else if b <= 126 then b
  else if b <= 160 then 162 + b
  else if b = 173 then 323
  else b

let spec_gpt2_cp_to_byte (cp:nat) : v:nat{v <= 256} =
  if cp < 33 then 256
  else if cp <= 126 then cp
  else if cp < 161 then 256
  else if cp = 173 then 256
  else if cp <= 255 then cp
  else if cp <= 288 then cp - 256
  else if cp <= 322 then cp - 162
  else if cp = 323 then 173
  else 256

let lemma_gpt2_wire_bijection (b:nat{b < 256})
  : Lemma (ensures spec_gpt2_cp_to_byte (spec_gpt2_byte_to_cp b) == b)
  = ()

let lemma_gpt2_wire_canonical (cp:nat)
  : Lemma (ensures (
      let b = spec_gpt2_cp_to_byte cp in
      b < 256 ==> spec_gpt2_byte_to_cp b == cp))
  = ()

fn gpt2_byte_to_cp
  (b:U8.t)
  requires emp
  returns out:U32.t
  ensures pure (U32.v out == spec_gpt2_byte_to_cp (U8.v b))
{
  let w = FStar.Int.Cast.uint8_to_uint32 b;
  if (U8.lte b 32uy) {
    U32.add 256ul w
  } else if (U8.lte b 126uy) {
    w
  } else if (U8.lte b 160uy) {
    U32.add 162ul w
  } else if (b = 173uy) {
    323ul
  } else {
    w
  }
}

fn gpt2_cp_to_byte
  (cp:U32.t)
  requires emp
  returns out:U32.t
  ensures pure (U32.v out == spec_gpt2_cp_to_byte (U32.v cp))
{
  if (U32.lt cp 33ul) {
    256ul
  } else if (U32.lte cp 126ul) {
    cp
  } else if (U32.lt cp 161ul) {
    256ul
  } else if (cp = 173ul) {
    256ul
  } else if (U32.lte cp 255ul) {
    cp
  } else if (U32.lte cp 288ul) {
    U32.sub cp 256ul
  } else if (U32.lte cp 322ul) {
    U32.sub cp 162ul
  } else if (cp = 323ul) {
    173ul
  } else {
    256ul
  }
}

let spec_hex_upper_enc (v:nat{v < 16}) : c:nat{c < 128} =
  if v < 10 then 48 + v else 55 + v

let spec_hex_upper_dec (c:nat{c < 256}) : v:nat{v < 16 \/ v == 255} =
  if c >= 48 && c <= 57 then c - 48
  else if c >= 65 && c <= 70 then c - 55
  else 255

let lemma_hex_upper_bijection (v:nat{v < 16})
  : Lemma (ensures spec_hex_upper_dec (spec_hex_upper_enc v) == v)
  = ()

let lemma_hex_upper_canonical (c:nat{c < 256})
  : Lemma (ensures (
      let v = spec_hex_upper_dec c in
      v < 16 ==> spec_hex_upper_enc v == c))
  = ()

fn hex_upper_decode_byte
  (c:U8.t)
  requires emp
  returns out:U8.t
  ensures pure (U8.v out == spec_hex_upper_dec (U8.v c))
{
  if (U8.gte c 48uy && U8.lte c 57uy) {
    U8.sub c 48uy
  } else if (U8.gte c 65uy && U8.lte c 70uy) {
    U8.sub c 55uy
  } else {
    255uy
  }
}

let spec_parse_hex_byte_tok (s:Seq.seq U8.t) : option (b:nat{b < 256}) =
  if Seq.length s <> 6 then None
  else
    let c0 = U8.v (Seq.index s 0) in
    let c1 = U8.v (Seq.index s 1) in
    let c2 = U8.v (Seq.index s 2) in
    let hi = spec_hex_upper_dec (U8.v (Seq.index s 3)) in
    let lo = spec_hex_upper_dec (U8.v (Seq.index s 4)) in
    let c5 = U8.v (Seq.index s 5) in
    if c0 = 60 && c1 = 48 && c2 = 120 && c5 = 62 && hi <> 255 && lo <> 255 then
      Some (hi * 16 + lo)
    else
      None

fn parse_hex_byte_token
  (buf:array U8.t)
  (#s:FStar.Ghost.erased (Seq.seq U8.t))
  (size:U32.t{U32.v size == Seq.length s})
  (out_byte:ref U8.t)
  (#p:perm)
  (#old_b:FStar.Ghost.erased U8.t)
  requires
    pts_to buf #p s **
    pts_to out_byte old_b
  returns ok:bool
  ensures exists* (bv:U8.t).
    pts_to buf #p s **
    pts_to out_byte bv **
    pure (
      (ok == false <==> (spec_parse_hex_byte_tok s == None /\ bv == 0uy)) /\
      (ok == true <==> spec_parse_hex_byte_tok s == Some (U8.v bv)))
{
  pts_to_len buf #p #s;
  if (not (size = 6ul)) {
    out_byte := 0uy;
    false
  } else {
    let c0 = buf.(0sz);
    let c1 = buf.(1sz);
    let c2 = buf.(2sz);
    let hi = hex_upper_decode_byte (buf.(3sz));
    let lo = hex_upper_decode_byte (buf.(4sz));
    let c5 = buf.(5sz);
    if (c0 = 60uy && c1 = 48uy && c2 = 120uy && c5 = 62uy && not (hi = 255uy) && not (lo = 255uy)) {
      out_byte := U8.add (U8.mul hi 16uy) lo;
      true
    } else {
      out_byte := 0uy;
      false
    }
  }
}

(* --- 5. Zero-Copy `PTOK` v1, v2 & v3 Binary Header Magic & Parameter Validator --- *)

(* v2/v3 `flags` byte layout:
     bit 0     (`f % 2`)       : `has_byte_fallback` (0..1)
     bits 1..2 (`(f / 2) % 4`) : `model_kind` (v2: 0..2 = BPE_BYTES, BPE_PAIRS, UNIGRAM; v3: 0..3 adds WORDPIECE)
     bits 3..7 (`f / 8`)       : `metaspace_prepend` (0 = NONE, 1 = ALWAYS, 2 = FIRST, 3 = UNCONDITIONAL; forces `f < 32`) *)
let spec_valid_v2_flags (f:nat{f < 256}) : bool =
  ((f / 2) % 4) <= 2 &&
  (f / 8) <= 3

(* In v3, all four 2-bit `model_kind` values `0..3` (BPE_BYTES, BPE_PAIRS, UNIGRAM, WORDPIECE) are valid,
   so `flags` is valid iff `metaspace_prepend = f / 8 <= 3` (equivalently `f <= 31`). *)
let spec_valid_v3_flags (f:nat{f < 256}) : bool =
  f <= 31

let spec_valid_ptok_header8 (s:Seq.seq U8.t{Seq.length s >= 8}) : bool =
  U8.v (Seq.index s 0) = 80 &&  (* 'P' *)
  U8.v (Seq.index s 1) = 84 &&  (* 'T' *)
  U8.v (Seq.index s 2) = 79 &&  (* 'O' *)
  U8.v (Seq.index s 3) = 75 &&  (* 'K' *)
  U8.v (Seq.index s 6) >= 9 && U8.v (Seq.index s 6) <= 22 &&
  ((U8.v (Seq.index s 4) = 1 &&
    U8.v (Seq.index s 5) >= 1 && U8.v (Seq.index s 5) <= 3 &&
    U8.v (Seq.index s 7) = 0) ||
   (U8.v (Seq.index s 4) = 2 &&
    U8.v (Seq.index s 5) >= 1 && U8.v (Seq.index s 5) <= 8 &&
    spec_valid_v2_flags (U8.v (Seq.index s 7))) ||
   (U8.v (Seq.index s 4) = 3 &&
    U8.v (Seq.index s 5) >= 1 && U8.v (Seq.index s 5) <= 12 &&
    spec_valid_v3_flags (U8.v (Seq.index s 7))))

fn ptok_check_magic8
  (hdr:array U8.t)
  (#s:FStar.Ghost.erased (Seq.seq U8.t))
  (size:U32.t{U32.v size == Seq.length s})
  (#p:perm)
  requires pts_to hdr #p s
  returns ok:bool
  ensures
    pts_to hdr #p s **
    pure (ok <==> (Seq.length s >= 8 /\ spec_valid_ptok_header8 s))
{
  pts_to_len hdr #p #s;
  if (U32.lt size 8ul) {
    false
  } else {
    let b0 = hdr.(0sz);
    let b1 = hdr.(1sz);
    let b2 = hdr.(2sz);
    let b3 = hdr.(3sz);
    let ver = hdr.(4sz);
    let prof = hdr.(5sz);
    let hexp = hdr.(6sz);
    let flg = hdr.(7sz);
    let magic_ok = (b0 = 80uy && b1 = 84uy && b2 = 79uy && b3 = 75uy &&
                    U8.gte hexp 9uy && U8.lte hexp 22uy);
    if (not magic_ok) {
      false
    } else if (ver = 1uy) {
      (U8.gte prof 1uy && U8.lte prof 3uy && flg = 0uy)
    } else if (ver = 2uy) {
      let mkind = U8.rem (U8.div flg 2uy) 4uy;
      let mprep = U8.div flg 8uy;
      (U8.gte prof 1uy && U8.lte prof 8uy &&
       U8.lte mkind 2uy &&
       U8.lte mprep 3uy)
    } else if (ver = 3uy) {
      (U8.gte prof 1uy && U8.lte prof 12uy &&
       U8.lte flg 31uy)
    } else {
      false
    }
  }
}
