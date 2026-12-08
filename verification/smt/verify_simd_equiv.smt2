; Bit-exact equivalence proofs between ARM64 NEON, x86-64 SSE2, and scalar C11 reference
; kernels in `native/runtime/ptok_simd.h` across all 2^128 16-byte lane inputs, plus
; ARMv8 CRC32CX 64-bit hardware instruction equivalence across all 2^96 (crc, word) inputs.
(set-logic QF_BV)

(declare-const b0  (_ BitVec 8))
(declare-const b1  (_ BitVec 8))
(declare-const b2  (_ BitVec 8))
(declare-const b3  (_ BitVec 8))
(declare-const b4  (_ BitVec 8))
(declare-const b5  (_ BitVec 8))
(declare-const b6  (_ BitVec 8))
(declare-const b7  (_ BitVec 8))
(declare-const b8  (_ BitVec 8))
(declare-const b9  (_ BitVec 8))
(declare-const b10 (_ BitVec 8))
(declare-const b11 (_ BitVec 8))
(declare-const b12 (_ BitVec 8))
(declare-const b13 (_ BitVec 8))
(declare-const b14 (_ BitVec 8))
(declare-const b15 (_ BitVec 8))

(define-fun neon_pair_byte ((lo (_ BitVec 8)) (hi (_ BitVec 8))) (_ BitVec 8)
  ((_ extract 11 4) (concat hi lo)))

(define-fun neon_narrow_u64
  ((m0 (_ BitVec 8)) (m1 (_ BitVec 8)) (m2 (_ BitVec 8)) (m3 (_ BitVec 8))
   (m4 (_ BitVec 8)) (m5 (_ BitVec 8)) (m6 (_ BitVec 8)) (m7 (_ BitVec 8))
   (m8 (_ BitVec 8)) (m9 (_ BitVec 8)) (m10 (_ BitVec 8)) (m11 (_ BitVec 8))
   (m12 (_ BitVec 8)) (m13 (_ BitVec 8)) (m14 (_ BitVec 8)) (m15 (_ BitVec 8)))
  (_ BitVec 64)
  (concat
    (neon_pair_byte m14 m15)
    (neon_pair_byte m12 m13)
    (neon_pair_byte m10 m11)
    (neon_pair_byte m8  m9)
    (neon_pair_byte m6  m7)
    (neon_pair_byte m4  m5)
    (neon_pair_byte m2  m3)
    (neon_pair_byte m0  m1)))

(define-fun exact_ctz64 ((x (_ BitVec 64))) (_ BitVec 32)
  (ite (= ((_ extract 0 0) x) #b1) (_ bv0 32)
  (ite (= ((_ extract 1 1) x) #b1) (_ bv1 32)
  (ite (= ((_ extract 2 2) x) #b1) (_ bv2 32)
  (ite (= ((_ extract 3 3) x) #b1) (_ bv3 32)
  (ite (= ((_ extract 4 4) x) #b1) (_ bv4 32)
  (ite (= ((_ extract 5 5) x) #b1) (_ bv5 32)
  (ite (= ((_ extract 6 6) x) #b1) (_ bv6 32)
  (ite (= ((_ extract 7 7) x) #b1) (_ bv7 32)
  (ite (= ((_ extract 8 8) x) #b1) (_ bv8 32)
  (ite (= ((_ extract 9 9) x) #b1) (_ bv9 32)
  (ite (= ((_ extract 10 10) x) #b1) (_ bv10 32)
  (ite (= ((_ extract 11 11) x) #b1) (_ bv11 32)
  (ite (= ((_ extract 12 12) x) #b1) (_ bv12 32)
  (ite (= ((_ extract 13 13) x) #b1) (_ bv13 32)
  (ite (= ((_ extract 14 14) x) #b1) (_ bv14 32)
  (ite (= ((_ extract 15 15) x) #b1) (_ bv15 32)
  (ite (= ((_ extract 16 16) x) #b1) (_ bv16 32)
  (ite (= ((_ extract 17 17) x) #b1) (_ bv17 32)
  (ite (= ((_ extract 18 18) x) #b1) (_ bv18 32)
  (ite (= ((_ extract 19 19) x) #b1) (_ bv19 32)
  (ite (= ((_ extract 20 20) x) #b1) (_ bv20 32)
  (ite (= ((_ extract 21 21) x) #b1) (_ bv21 32)
  (ite (= ((_ extract 22 22) x) #b1) (_ bv22 32)
  (ite (= ((_ extract 23 23) x) #b1) (_ bv23 32)
  (ite (= ((_ extract 24 24) x) #b1) (_ bv24 32)
  (ite (= ((_ extract 25 25) x) #b1) (_ bv25 32)
  (ite (= ((_ extract 26 26) x) #b1) (_ bv26 32)
  (ite (= ((_ extract 27 27) x) #b1) (_ bv27 32)
  (ite (= ((_ extract 28 28) x) #b1) (_ bv28 32)
  (ite (= ((_ extract 29 29) x) #b1) (_ bv29 32)
  (ite (= ((_ extract 30 30) x) #b1) (_ bv30 32)
  (ite (= ((_ extract 31 31) x) #b1) (_ bv31 32)
  (ite (= ((_ extract 32 32) x) #b1) (_ bv32 32)
  (ite (= ((_ extract 33 33) x) #b1) (_ bv33 32)
  (ite (= ((_ extract 34 34) x) #b1) (_ bv34 32)
  (ite (= ((_ extract 35 35) x) #b1) (_ bv35 32)
  (ite (= ((_ extract 36 36) x) #b1) (_ bv36 32)
  (ite (= ((_ extract 37 37) x) #b1) (_ bv37 32)
  (ite (= ((_ extract 38 38) x) #b1) (_ bv38 32)
  (ite (= ((_ extract 39 39) x) #b1) (_ bv39 32)
  (ite (= ((_ extract 40 40) x) #b1) (_ bv40 32)
  (ite (= ((_ extract 41 41) x) #b1) (_ bv41 32)
  (ite (= ((_ extract 42 42) x) #b1) (_ bv42 32)
  (ite (= ((_ extract 43 43) x) #b1) (_ bv43 32)
  (ite (= ((_ extract 44 44) x) #b1) (_ bv44 32)
  (ite (= ((_ extract 45 45) x) #b1) (_ bv45 32)
  (ite (= ((_ extract 46 46) x) #b1) (_ bv46 32)
  (ite (= ((_ extract 47 47) x) #b1) (_ bv47 32)
  (ite (= ((_ extract 48 48) x) #b1) (_ bv48 32)
  (ite (= ((_ extract 49 49) x) #b1) (_ bv49 32)
  (ite (= ((_ extract 50 50) x) #b1) (_ bv50 32)
  (ite (= ((_ extract 51 51) x) #b1) (_ bv51 32)
  (ite (= ((_ extract 52 52) x) #b1) (_ bv52 32)
  (ite (= ((_ extract 53 53) x) #b1) (_ bv53 32)
  (ite (= ((_ extract 54 54) x) #b1) (_ bv54 32)
  (ite (= ((_ extract 55 55) x) #b1) (_ bv55 32)
  (ite (= ((_ extract 56 56) x) #b1) (_ bv56 32)
  (ite (= ((_ extract 57 57) x) #b1) (_ bv57 32)
  (ite (= ((_ extract 58 58) x) #b1) (_ bv58 32)
  (ite (= ((_ extract 59 59) x) #b1) (_ bv59 32)
  (ite (= ((_ extract 60 60) x) #b1) (_ bv60 32)
  (ite (= ((_ extract 61 61) x) #b1) (_ bv61 32)
  (ite (= ((_ extract 62 62) x) #b1) (_ bv62 32)
       (_ bv63 32)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) )

(define-fun neon_first_hit ((mask (_ BitVec 64))) (_ BitVec 32)
  (ite (= mask #x0000000000000000) (_ bv16 32) (bvlshr (exact_ctz64 mask) (_ bv2 32))))

(define-fun sse2_movemask
  ((m0 (_ BitVec 8)) (m1 (_ BitVec 8)) (m2 (_ BitVec 8)) (m3 (_ BitVec 8))
   (m4 (_ BitVec 8)) (m5 (_ BitVec 8)) (m6 (_ BitVec 8)) (m7 (_ BitVec 8))
   (m8 (_ BitVec 8)) (m9 (_ BitVec 8)) (m10 (_ BitVec 8)) (m11 (_ BitVec 8))
   (m12 (_ BitVec 8)) (m13 (_ BitVec 8)) (m14 (_ BitVec 8)) (m15 (_ BitVec 8)))
  (_ BitVec 16)
  (concat
    ((_ extract 7 7) m15) ((_ extract 7 7) m14) ((_ extract 7 7) m13) ((_ extract 7 7) m12)
    ((_ extract 7 7) m11) ((_ extract 7 7) m10) ((_ extract 7 7) m9)  ((_ extract 7 7) m8)
    ((_ extract 7 7) m7)  ((_ extract 7 7) m6)  ((_ extract 7 7) m5)  ((_ extract 7 7) m4)
    ((_ extract 7 7) m3)  ((_ extract 7 7) m2)  ((_ extract 7 7) m1)  ((_ extract 7 7) m0)))

(define-fun sse2_first_hit ((mask16 (_ BitVec 16))) (_ BitVec 32)
  (ite (= mask16 #x0000) (_ bv16 32) (exact_ctz64 ((_ zero_extend 48) mask16))))

(define-fun mask_ff ((cond Bool)) (_ BitVec 8)
  (ite cond #xff #x00))

; --- Theorem 1: ptok_simd_first_non_ascii16 (NEON == SSE2 == Scalar across all 2^128 inputs) ---
(define-fun scalar_non_ascii () (_ BitVec 32)
  (ite (bvuge b0  #x80) (_ bv0 32)
  (ite (bvuge b1  #x80) (_ bv1 32)
  (ite (bvuge b2  #x80) (_ bv2 32)
  (ite (bvuge b3  #x80) (_ bv3 32)
  (ite (bvuge b4  #x80) (_ bv4 32)
  (ite (bvuge b5  #x80) (_ bv5 32)
  (ite (bvuge b6  #x80) (_ bv6 32)
  (ite (bvuge b7  #x80) (_ bv7 32)
  (ite (bvuge b8  #x80) (_ bv8 32)
  (ite (bvuge b9  #x80) (_ bv9 32)
  (ite (bvuge b10 #x80) (_ bv10 32)
  (ite (bvuge b11 #x80) (_ bv11 32)
  (ite (bvuge b12 #x80) (_ bv12 32)
  (ite (bvuge b13 #x80) (_ bv13 32)
  (ite (bvuge b14 #x80) (_ bv14 32)
  (ite (bvuge b15 #x80) (_ bv15 32) (_ bv16 32))))))))))))))))))

(define-fun neon_msb ((x (_ BitVec 8))) (_ BitVec 8) (mask_ff (bvslt x #x00)))
(define-fun neon_non_ascii () (_ BitVec 32)
  (neon_first_hit (neon_narrow_u64
    (neon_msb b0)  (neon_msb b1)  (neon_msb b2)  (neon_msb b3)
    (neon_msb b4)  (neon_msb b5)  (neon_msb b6)  (neon_msb b7)
    (neon_msb b8)  (neon_msb b9)  (neon_msb b10) (neon_msb b11)
    (neon_msb b12) (neon_msb b13) (neon_msb b14) (neon_msb b15))))

(define-fun sse2_non_ascii () (_ BitVec 32)
  (sse2_first_hit (sse2_movemask b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15)))

(push)
(assert (or (not (= neon_non_ascii scalar_non_ascii))
            (not (= sse2_non_ascii scalar_non_ascii))))
(check-sat)
(pop)

; --- Theorem 2: ptok_simd_ascii_lower_run16 (NEON == SSE2 == Scalar across all 2^128 inputs) ---
(define-fun is_not_lower ((x (_ BitVec 8))) Bool (bvuge (bvsub x #x61) #x1a))
(define-fun scalar_lower_run () (_ BitVec 32)
  (ite (is_not_lower b0)  (_ bv0 32)
  (ite (is_not_lower b1)  (_ bv1 32)
  (ite (is_not_lower b2)  (_ bv2 32)
  (ite (is_not_lower b3)  (_ bv3 32)
  (ite (is_not_lower b4)  (_ bv4 32)
  (ite (is_not_lower b5)  (_ bv5 32)
  (ite (is_not_lower b6)  (_ bv6 32)
  (ite (is_not_lower b7)  (_ bv7 32)
  (ite (is_not_lower b8)  (_ bv8 32)
  (ite (is_not_lower b9)  (_ bv9 32)
  (ite (is_not_lower b10) (_ bv10 32)
  (ite (is_not_lower b11) (_ bv11 32)
  (ite (is_not_lower b12) (_ bv12 32)
  (ite (is_not_lower b13) (_ bv13 32)
  (ite (is_not_lower b14) (_ bv14 32)
  (ite (is_not_lower b15) (_ bv15 32) (_ bv16 32))))))))))))))))))

(define-fun neon_stop_lower ((x (_ BitVec 8))) (_ BitVec 8)
  (mask_ff (bvuge (bvsub x #x61) #x1a)))
(define-fun sse2_stop_lower ((x (_ BitVec 8))) (_ BitVec 8)
  (mask_ff (bvsgt (bvsub x #xe1) #x99))) ; -103 in 8-bit two's complement is 0x99

(define-fun neon_lower_run () (_ BitVec 32)
  (neon_first_hit (neon_narrow_u64
    (neon_stop_lower b0)  (neon_stop_lower b1)  (neon_stop_lower b2)  (neon_stop_lower b3)
    (neon_stop_lower b4)  (neon_stop_lower b5)  (neon_stop_lower b6)  (neon_stop_lower b7)
    (neon_stop_lower b8)  (neon_stop_lower b9)  (neon_stop_lower b10) (neon_stop_lower b11)
    (neon_stop_lower b12) (neon_stop_lower b13) (neon_stop_lower b14) (neon_stop_lower b15))))

(define-fun sse2_lower_run () (_ BitVec 32)
  (sse2_first_hit (sse2_movemask
    (sse2_stop_lower b0)  (sse2_stop_lower b1)  (sse2_stop_lower b2)  (sse2_stop_lower b3)
    (sse2_stop_lower b4)  (sse2_stop_lower b5)  (sse2_stop_lower b6)  (sse2_stop_lower b7)
    (sse2_stop_lower b8)  (sse2_stop_lower b9)  (sse2_stop_lower b10) (sse2_stop_lower b11)
    (sse2_stop_lower b12) (sse2_stop_lower b13) (sse2_stop_lower b14) (sse2_stop_lower b15))))

(push)
(assert (or (not (= neon_lower_run scalar_lower_run))
            (not (= sse2_lower_run scalar_lower_run))))
(check-sat)
(pop)

; --- Theorem 3: ptok_simd_ascii_alpha_run16 (NEON == SSE2 == Scalar across all 2^128 inputs) ---
; Also proves `(b | 0x20) - 'a' < 26` iff `('A' <= b <= 'Z') || ('a' <= b <= 'z')`!
(define-fun exact_not_ascii_alpha ((x (_ BitVec 8))) Bool
  (not (or (and (bvuge x #x41) (bvule x #x5a))
           (and (bvuge x #x61) (bvule x #x7a)))))

(define-fun scalar_alpha_run () (_ BitVec 32)
  (ite (exact_not_ascii_alpha b0)  (_ bv0 32)
  (ite (exact_not_ascii_alpha b1)  (_ bv1 32)
  (ite (exact_not_ascii_alpha b2)  (_ bv2 32)
  (ite (exact_not_ascii_alpha b3)  (_ bv3 32)
  (ite (exact_not_ascii_alpha b4)  (_ bv4 32)
  (ite (exact_not_ascii_alpha b5)  (_ bv5 32)
  (ite (exact_not_ascii_alpha b6)  (_ bv6 32)
  (ite (exact_not_ascii_alpha b7)  (_ bv7 32)
  (ite (exact_not_ascii_alpha b8)  (_ bv8 32)
  (ite (exact_not_ascii_alpha b9)  (_ bv9 32)
  (ite (exact_not_ascii_alpha b10) (_ bv10 32)
  (ite (exact_not_ascii_alpha b11) (_ bv11 32)
  (ite (exact_not_ascii_alpha b12) (_ bv12 32)
  (ite (exact_not_ascii_alpha b13) (_ bv13 32)
  (ite (exact_not_ascii_alpha b14) (_ bv14 32)
  (ite (exact_not_ascii_alpha b15) (_ bv15 32) (_ bv16 32))))))))))))))))))

(define-fun neon_stop_alpha ((x (_ BitVec 8))) (_ BitVec 8)
  (mask_ff (bvuge (bvsub (bvor x #x20) #x61) #x1a)))
(define-fun sse2_stop_alpha ((x (_ BitVec 8))) (_ BitVec 8)
  (mask_ff (bvsgt (bvsub (bvor x #x20) #xe1) #x99)))

(define-fun neon_alpha_run () (_ BitVec 32)
  (neon_first_hit (neon_narrow_u64
    (neon_stop_alpha b0)  (neon_stop_alpha b1)  (neon_stop_alpha b2)  (neon_stop_alpha b3)
    (neon_stop_alpha b4)  (neon_stop_alpha b5)  (neon_stop_alpha b6)  (neon_stop_alpha b7)
    (neon_stop_alpha b8)  (neon_stop_alpha b9)  (neon_stop_alpha b10) (neon_stop_alpha b11)
    (neon_stop_alpha b12) (neon_stop_alpha b13) (neon_stop_alpha b14) (neon_stop_alpha b15))))

(define-fun sse2_alpha_run () (_ BitVec 32)
  (sse2_first_hit (sse2_movemask
    (sse2_stop_alpha b0)  (sse2_stop_alpha b1)  (sse2_stop_alpha b2)  (sse2_stop_alpha b3)
    (sse2_stop_alpha b4)  (sse2_stop_alpha b5)  (sse2_stop_alpha b6)  (sse2_stop_alpha b7)
    (sse2_stop_alpha b8)  (sse2_stop_alpha b9)  (sse2_stop_alpha b10) (sse2_stop_alpha b11)
    (sse2_stop_alpha b12) (sse2_stop_alpha b13) (sse2_stop_alpha b14) (sse2_stop_alpha b15))))

(push)
(assert (or (not (= neon_alpha_run scalar_alpha_run))
            (not (= sse2_alpha_run scalar_alpha_run))))
(check-sat)
(pop)

; --- Theorem 4: ptok_simd_ascii_space_run16 (NEON == SSE2 == Scalar across all 2^128 inputs) ---
(define-fun scalar_space_run () (_ BitVec 32)
  (ite (not (= b0  #x20)) (_ bv0 32)
  (ite (not (= b1  #x20)) (_ bv1 32)
  (ite (not (= b2  #x20)) (_ bv2 32)
  (ite (not (= b3  #x20)) (_ bv3 32)
  (ite (not (= b4  #x20)) (_ bv4 32)
  (ite (not (= b5  #x20)) (_ bv5 32)
  (ite (not (= b6  #x20)) (_ bv6 32)
  (ite (not (= b7  #x20)) (_ bv7 32)
  (ite (not (= b8  #x20)) (_ bv8 32)
  (ite (not (= b9  #x20)) (_ bv9 32)
  (ite (not (= b10 #x20)) (_ bv10 32)
  (ite (not (= b11 #x20)) (_ bv11 32)
  (ite (not (= b12 #x20)) (_ bv12 32)
  (ite (not (= b13 #x20)) (_ bv13 32)
  (ite (not (= b14 #x20)) (_ bv14 32)
  (ite (not (= b15 #x20)) (_ bv15 32) (_ bv16 32))))))))))))))))))

(define-fun neon_stop_space ((x (_ BitVec 8))) (_ BitVec 8)
  (bvnot (mask_ff (= x #x20))))
(define-fun sse2_stop_space ((x (_ BitVec 8))) (_ BitVec 8)
  (bvxor (mask_ff (= x #x20)) #xff))

(define-fun neon_space_run () (_ BitVec 32)
  (neon_first_hit (neon_narrow_u64
    (neon_stop_space b0)  (neon_stop_space b1)  (neon_stop_space b2)  (neon_stop_space b3)
    (neon_stop_space b4)  (neon_stop_space b5)  (neon_stop_space b6)  (neon_stop_space b7)
    (neon_stop_space b8)  (neon_stop_space b9)  (neon_stop_space b10) (neon_stop_space b11)
    (neon_stop_space b12) (neon_stop_space b13) (neon_stop_space b14) (neon_stop_space b15))))

(define-fun sse2_space_run () (_ BitVec 32)
  (sse2_first_hit (sse2_movemask
    (sse2_stop_space b0)  (sse2_stop_space b1)  (sse2_stop_space b2)  (sse2_stop_space b3)
    (sse2_stop_space b4)  (sse2_stop_space b5)  (sse2_stop_space b6)  (sse2_stop_space b7)
    (sse2_stop_space b8)  (sse2_stop_space b9)  (sse2_stop_space b10) (sse2_stop_space b11)
    (sse2_stop_space b12) (sse2_stop_space b13) (sse2_stop_space b14) (sse2_stop_space b15))))

(push)
(assert (or (not (= neon_space_run scalar_space_run))
            (not (= sse2_space_run scalar_space_run))))
(check-sat)
(pop)

; --- Theorem 5: Castagnoli CRC32C 8-byte step vs bytewise reflected GF(2) specification ---
(declare-const crc_in (_ BitVec 32))
(declare-const word64 (_ BitVec 64))

(define-fun crc32c_bit ((c (_ BitVec 32))) (_ BitVec 32)
  (bvxor (bvlshr c (_ bv1 32))
         (bvand ((_ sign_extend 31) ((_ extract 0 0) c)) #x82f63b78)))

(define-fun crc32c_byte ((c (_ BitVec 32)) (b (_ BitVec 8))) (_ BitVec 32)
  (crc32c_bit (crc32c_bit (crc32c_bit (crc32c_bit
    (crc32c_bit (crc32c_bit (crc32c_bit (crc32c_bit
      (bvxor c ((_ zero_extend 24) b)))))))))))

(define-fun crc32c_8bytes_seq ((c (_ BitVec 32)) (w (_ BitVec 64))) (_ BitVec 32)
  (crc32c_byte
    (crc32c_byte
      (crc32c_byte
        (crc32c_byte
          (crc32c_byte
            (crc32c_byte
              (crc32c_byte
                (crc32c_byte c ((_ extract 7 0) w))
                ((_ extract 15 8) w))
              ((_ extract 23 16) w))
            ((_ extract 31 24) w))
          ((_ extract 39 32) w))
        ((_ extract 47 40) w))
      ((_ extract 55 48) w))
    ((_ extract 63 56) w)))

(define-fun crc32c_u64_bit ((x (_ BitVec 64))) (_ BitVec 64)
  (bvxor (bvlshr x (_ bv1 64))
         (bvand ((_ sign_extend 63) ((_ extract 0 0) x)) #x0000000082f63b78)))

(define-fun crc32c_u64_8 ((x (_ BitVec 64))) (_ BitVec 64)
  (crc32c_u64_bit (crc32c_u64_bit (crc32c_u64_bit (crc32c_u64_bit
    (crc32c_u64_bit (crc32c_u64_bit (crc32c_u64_bit (crc32c_u64_bit x)))))))))

(define-fun crc32c_u64_hw ((c (_ BitVec 32)) (w (_ BitVec 64))) (_ BitVec 32)
  ((_ extract 31 0)
    (crc32c_u64_8 (crc32c_u64_8 (crc32c_u64_8 (crc32c_u64_8
      (crc32c_u64_8 (crc32c_u64_8 (crc32c_u64_8 (crc32c_u64_8
        (bvxor ((_ zero_extend 32) c) w)))))))))))

(push)
(assert (not (= (crc32c_8bytes_seq crc_in word64) (crc32c_u64_hw crc_in word64))))
(check-sat)
(pop)

; --- Theorem 6: 64-bit packed heap key `(rank << 32) | left` == lexicographic `(r1, l1) < (r2, l2)` ---
(declare-const r1 (_ BitVec 32))
(declare-const l1 (_ BitVec 32))
(declare-const r2 (_ BitVec 32))
(declare-const l2 (_ BitVec 32))

(define-fun lex_lt () Bool
  (or (bvult r1 r2) (and (= r1 r2) (bvult l1 l2))))
(define-fun packed_lt () Bool
  (bvult (concat r1 l1) (concat r2 l2)))

(push)
(assert (not (= lex_lt packed_lt)))
(check-sat)
(pop)

; --- Theorem 7: 3-byte CJK UTF-8 fast-path (`b0 in [0xE1..0xEC] U [0xEE..0xEF]`) == RFC 3629 spec ---
(define-fun is_cont_bv ((x (_ BitVec 8))) Bool
  (= (bvand x #xc0) #x80))

(define-fun fast_utf8_3b_hit () Bool
  (and (or (and (bvuge b0 #xe1) (bvule b0 #xec))
           (and (bvuge b0 #xee) (bvule b0 #xef)))
       (is_cont_bv b1)
       (is_cont_bv b2)))

(define-fun fast_utf8_3b_cp () (_ BitVec 32)
  (bvor (bvshl (bvand ((_ zero_extend 24) b0) #x0000000f) (_ bv12 32))
        (bvor (bvshl (bvand ((_ zero_extend 24) b1) #x0000003f) (_ bv6 32))
              (bvand ((_ zero_extend 24) b2) #x0000003f))))

(define-fun spec_utf8_3b_cp () (_ BitVec 32)
  (bvadd (bvmul (bvsub ((_ zero_extend 24) b0) (_ bv224 32)) (_ bv4096 32))
         (bvadd (bvmul (bvsub ((_ zero_extend 24) b1) (_ bv128 32)) (_ bv64 32))
                (bvsub ((_ zero_extend 24) b2) (_ bv128 32)))))

(push)
(assert (and fast_utf8_3b_hit
             (or (not (= fast_utf8_3b_cp spec_utf8_3b_cp))
                 (bvult fast_utf8_3b_cp #x00000800)
                 (and (bvuge fast_utf8_3b_cp #x0000d800) (bvule fast_utf8_3b_cp #x0000dfff))
                 (bvugt fast_utf8_3b_cp #x0000ffff))))
(check-sat)
(pop)

; --- Theorems 8–9: carry-free eight-byte ASCII letter masks in ptok_pretok.c ---
(define-fun ascii_word8 () (_ BitVec 64)
  (concat b7 b6 b5 b4 b3 b2 b1 b0))
(define-fun packed_stop8 ((fold (_ BitVec 64))) (_ BitVec 64)
  (let ((ascii (bvand (bvor ascii_word8 fold) #x7f7f7f7f7f7f7f7f)))
    (bvand #x8080808080808080
      (bvor ascii_word8
        (bvnot (bvxor (bvadd ascii #x1f1f1f1f1f1f1f1f)
                      (bvadd ascii #x0505050505050505)))))))
(define-fun stop_byte ((b (_ BitVec 8)) (fold (_ BitVec 8))) (_ BitVec 8)
  (ite (is_not_lower (bvor b fold)) #x80 #x00))
(define-fun scalar_stop8 ((fold (_ BitVec 8))) (_ BitVec 64)
  (concat (stop_byte b7 fold) (stop_byte b6 fold) (stop_byte b5 fold) (stop_byte b4 fold)
          (stop_byte b3 fold) (stop_byte b2 fold) (stop_byte b1 fold) (stop_byte b0 fold)))
(push)
(assert (not (= (packed_stop8 #x0000000000000000) (scalar_stop8 #x00))))
(check-sat)
(pop)
(push)
(assert (not (= (packed_stop8 #x2020202020202020) (scalar_stop8 #x20))))
(check-sat)
(pop)
