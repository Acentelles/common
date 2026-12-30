//! The fp64 field with modulus `2^64 - 59` and its quadratic extension.

use core::ops::{Add, Mul, Sub};

use super::transcript::Blake2sTranscript;

pub(crate) const MODULUS: u64 = u64::MAX - 58;
const RADIX_RESIDUE: u64 = MODULUS.wrapping_neg();

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Fq(u64);

impl Fq {
    pub(crate) const ZERO: Self = Self(0);
    pub(crate) const ONE: Self = Self(1);

    #[inline(always)]
    pub(crate) const fn raw(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub(crate) fn from_integer(value: u128) -> Self {
        // 2^64 is 59 modulo q.
        Self::reduce_folded(u128::from(value as u64) + u128::from(RADIX_RESIDUE) * (value >> 64))
    }

    /// Reduce `(lo + (hi << 32)) mod q` when `hi < 2^57`.
    #[cfg(any(test, all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline(always)]
    pub(crate) fn from_shifted_u64s(lo: u64, hi: u64) -> Self {
        debug_assert!(hi < (1u64 << 57));
        let (s, c1) = lo.overflowing_add(hi << 32);
        let top = (hi >> 32) + u64::from(c1);
        let (r, c2) = s.overflowing_add(top * RADIX_RESIDUE);
        Self(if c2 || r >= MODULUS {
            r.wrapping_sub(MODULUS)
        } else {
            r
        })
    }

    /// The high part of an already folded product sum is at most 179.
    #[inline(always)]
    fn reduce_folded(value: u128) -> Self {
        let (sum, carry) = (value as u64).overflowing_add((value >> 64) as u64 * RADIX_RESIDUE);
        Self(if carry || sum >= MODULUS {
            sum.wrapping_sub(MODULUS)
        } else {
            sum
        })
    }

    /// Multiply by `2^shift` modulo q.
    #[inline(always)]
    pub(crate) fn scale_pow2(self, shift: u32) -> Self {
        debug_assert!(shift <= 64);
        if shift == 0 {
            return self;
        }
        // For shift <= 57, `hi * 59 < 59 * 2^57 < 2^63`, so when `lo + hi * 59`
        // overflows u64, `sum < 2^63 < MODULUS - 59` and one subtraction suffices.
        if shift <= 57 {
            let lo = self.0 << shift;
            let hi = self.0 >> (64 - shift);
            let (sum, carry) = lo.overflowing_add(hi * RADIX_RESIDUE);
            return Self(if carry || sum >= MODULUS {
                sum.wrapping_sub(MODULUS)
            } else {
                sum
            });
        }
        Self::from_integer(u128::from(self.0) << shift)
    }

    /// Reduce two unreduced products together, doubling the second for
    /// the real coordinate in the basis with u² = 2.
    #[inline(always)]
    fn sum_products<const SHIFT: u32>(a: u128, b: u128) -> Self {
        let low = u128::from(a as u64) + (u128::from(b as u64) << SHIFT);
        let high = (a >> 64) + ((b >> 64) << SHIFT);
        Self::reduce_folded(low + u128::from(RADIX_RESIDUE) * high)
    }

    #[inline(always)]
    fn from_canonical(value: u64) -> Option<Self> {
        (value < MODULUS).then_some(Self(value))
    }
}

impl Add for Fq {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (sum, carry) = self.0.overflowing_add(rhs.0);
        Self(if carry || sum >= MODULUS {
            sum.wrapping_sub(MODULUS)
        } else {
            sum
        })
    }
}

impl Sub for Fq {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let (difference, borrow) = self.0.overflowing_sub(rhs.0);
        Self(if borrow {
            difference.wrapping_add(MODULUS)
        } else {
            difference
        })
    }
}

impl Mul for Fq {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::from_integer(u128::from(self.0) * u128::from(rhs.0))
    }
}

/// Coordinates in the basis \(1,u\), where \(u^2=2\).
///
/// The prime is 5 modulo 8, so 2 is a quadratic nonresidue.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Fq2([Fq; 2]);

impl Fq2 {
    pub(crate) const ZERO: Self = Self([Fq::ZERO; 2]);
    pub(crate) const ONE: Self = Self([Fq::ONE, Fq::ZERO]);

    #[inline(always)]
    pub(crate) fn from_coordinates(coordinates: [u128; 2]) -> Self {
        Self(coordinates.map(Fq::from_integer))
    }

    #[cfg(any(test, all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline(always)]
    pub(crate) fn from_shifted_u64s(r_lo: u64, r_hi: u64, i_lo: u64, i_hi: u64) -> Self {
        Self([
            Fq::from_shifted_u64s(r_lo, r_hi),
            Fq::from_shifted_u64s(i_lo, i_hi),
        ])
    }

    #[inline(always)]
    pub(crate) fn coordinates(self) -> [u128; 2] {
        self.0.map(|value| u128::from(value.0))
    }

    #[inline(always)]
    pub(crate) const fn raw_coordinates(self) -> [u64; 2] {
        [self.0[0].raw(), self.0[1].raw()]
    }

    #[inline(always)]
    pub(crate) fn scale(self, by: u128) -> Self {
        let by = Fq::from_integer(by);
        Self(self.0.map(|coordinate| coordinate * by))
    }

    #[inline(always)]
    pub(crate) fn scale_pow2(self, shift: u32) -> Self {
        Self([self.0[0].scale_pow2(shift), self.0[1].scale_pow2(shift)])
    }

    #[inline(always)]
    pub(crate) fn double(self) -> Self {
        self + self
    }

    pub(crate) fn to_bytes(self) -> [u8; 16] {
        let mut bytes = [0; 16];
        let (a, b) = bytes.split_at_mut(8);
        a.copy_from_slice(&self.0[0].0.to_le_bytes());
        b.copy_from_slice(&self.0[1].0.to_le_bytes());
        bytes
    }

    pub(crate) fn from_bytes(bytes: &[u8; 16]) -> Option<Self> {
        let coordinates = bytes.as_chunks::<8>().0;
        Some(Self([
            Fq::from_canonical(u64::from_le_bytes(coordinates[0]))?,
            Fq::from_canonical(u64::from_le_bytes(coordinates[1]))?,
        ]))
    }

    pub(crate) fn sample(transcript: &mut Blake2sTranscript) -> Self {
        loop {
            let mut candidate = [0; 16];
            transcript.fill_sampling_bytes(&mut candidate);
            if let Some(value) = Self::from_bytes(&candidate) {
                return value;
            }
        }
    }
}

impl From<Fq> for Fq2 {
    #[inline(always)]
    fn from(value: Fq) -> Self {
        Self([value, Fq::ZERO])
    }
}

impl Add for Fq2 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let [a, b] = self.0;
        let [c, d] = rhs.0;
        Self([a + c, b + d])
    }
}

impl Sub for Fq2 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let [a, b] = self.0;
        let [c, d] = rhs.0;
        Self([a - c, b - d])
    }
}

impl Mul for Fq2 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let [a, b] = self.0.map(|value| u128::from(value.0));
        let [c, d] = rhs.0.map(|value| u128::from(value.0));
        Self([
            Fq::sum_products::<1>(a * c, b * d),
            Fq::sum_products::<0>(a * d, b * c),
        ])
    }
}

/// Unreduced accumulator for sums of `Fq2` elements and products.
///
/// Splits each 128-bit product into its low and high 64-bit limbs and sums
/// them independently in `u128`s, deferring reduction modulo `2^64 - 59`
/// until [`Self::finish`]. Holds over `2^62` products without overflow.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Fq2Acc {
    r_lo: u128,
    r_hi: u128,
    i_lo: u128,
    i_hi: u128,
}

impl Fq2Acc {
    #[inline(always)]
    pub(crate) fn add_fq2(&mut self, value: Fq2) {
        self.r_lo += u128::from(value.0[0].0);
        self.i_lo += u128::from(value.0[1].0);
    }

    #[inline(always)]
    pub(crate) fn add_scaled_u64(&mut self, value: Fq2, by: u64) {
        let by = u128::from(by);
        let r = u128::from(value.0[0].0) * by;
        let i = u128::from(value.0[1].0) * by;
        self.r_lo += u128::from(r as u64);
        self.r_hi += r >> 64;
        self.i_lo += u128::from(i as u64);
        self.i_hi += i >> 64;
    }

    #[inline(always)]
    pub(crate) fn add_mul(&mut self, lhs: Fq2, rhs: Fq2) {
        let [a, b] = lhs.raw_coordinates();
        let [c, d] = rhs.raw_coordinates();
        let ac = u128::from(a) * u128::from(c);
        let bd = u128::from(b) * u128::from(d);
        let ad = u128::from(a) * u128::from(d);
        let bc = u128::from(b) * u128::from(c);
        self.r_lo += u128::from(ac as u64) + (u128::from(bd as u64) << 1);
        self.r_hi += (ac >> 64) + ((bd >> 64) << 1);
        self.i_lo += u128::from(ad as u64) + u128::from(bc as u64);
        self.i_hi += (ad >> 64) + (bc >> 64);
    }

    #[inline(always)]
    pub(crate) fn merge(&mut self, other: Self) {
        self.r_lo += other.r_lo;
        self.r_hi += other.r_hi;
        self.i_lo += other.i_lo;
        self.i_hi += other.i_hi;
    }

    #[inline(always)]
    fn reduce_pair(lo: u128, hi: u128) -> Fq {
        let lo_q = Fq::from_integer(lo);
        let hi_q = Fq::from_integer(hi);
        Fq::from_integer(u128::from(lo_q.0) + u128::from(hi_q.0) * u128::from(RADIX_RESIDUE))
    }

    #[inline(always)]
    pub(crate) fn finish(self) -> Fq2 {
        Fq2([
            Self::reduce_pair(self.r_lo, self.r_hi),
            Self::reduce_pair(self.i_lo, self.i_hi),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_field_matches_integer_modular_arithmetic() {
        let q = u128::from(MODULUS);
        let values = [0, 1, 2, q / 2, q - 2, q - 1];
        for a in values {
            for b in values {
                let lhs = Fq::from_integer(a);
                let rhs = Fq::from_integer(b);
                assert_eq!(u128::from((lhs + rhs).0), (a + b) % q);
                assert_eq!(u128::from((lhs - rhs).0), (a + q - b) % q);
                assert_eq!(u128::from((lhs * rhs).0), a * b % q);
            }
        }
        assert_eq!(u128::from(Fq::from_integer(u128::MAX).0), u128::MAX % q);
        for lo in [0u64, 1, MODULUS - 1, MODULUS, u64::MAX] {
            for hi in [0u64, 1, (1u64 << 32) - 1, 1u64 << 56, (1u64 << 57) - 1] {
                let exact = (u128::from(lo) + (u128::from(hi) << 32)) % q;
                assert_eq!(u128::from(Fq::from_shifted_u64s(lo, hi).0), exact);
            }
        }
    }

    #[test]
    fn extension_uses_the_quadratic_basis_and_canonical_encoding() {
        let u = Fq2::from_coordinates([0, 1]);
        assert_eq!(u * u, Fq2::from_coordinates([2, 0]));
        // Euler's criterion certifies irreducibility of X^2 - 2.
        let mut base = Fq(2);
        let mut power = Fq::ONE;
        let mut exponent = (MODULUS - 1) / 2;
        while exponent != 0 {
            if exponent & 1 != 0 {
                power = power * base;
            }
            base = base * base;
            exponent >>= 1;
        }
        assert_eq!(power, Fq(MODULUS - 1));

        let value = Fq2::from_coordinates([3, 5]);
        assert_eq!(
            (value * Fq2::from_coordinates([7, 11])).coordinates(),
            [131, 68],
        );
        assert_eq!(Fq2::from_bytes(&value.to_bytes()), Some(value));
        for coordinate in [0, 8] {
            let mut invalid = value.to_bytes();
            invalid[coordinate..coordinate + 8].copy_from_slice(&MODULUS.to_le_bytes());
            assert_eq!(Fq2::from_bytes(&invalid), None);
        }
        let mut prover = Blake2sTranscript::with_domain("Halo2 fp64 field test");
        let mut verifier = Blake2sTranscript::with_domain("Halo2 fp64 field test");
        for _ in 0..32 {
            let sampled = Fq2::sample(&mut prover);
            assert_eq!(Fq2::sample(&mut verifier), sampled);
            assert_eq!(Fq2::from_bytes(&sampled.to_bytes()), Some(sampled));
        }
    }

    #[test]
    fn extension_product_matches_separate_coordinate_reductions() {
        let values = [Fq::ZERO, Fq::ONE, Fq(MODULUS / 2), Fq(MODULUS - 1)];
        for a in values {
            for b in values {
                for c in values {
                    for d in values {
                        let bd = b * d;
                        assert_eq!(
                            Fq2([a, b]) * Fq2([c, d]),
                            Fq2([a * c + bd + bd, a * d + b * c])
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scale_pow2_and_acc_match_exact_arithmetic() {
        let values = [
            Fq::ZERO,
            Fq::ONE,
            Fq(2),
            Fq(MODULUS / 2),
            Fq(MODULUS - 2),
            Fq(MODULUS - 1),
        ];
        for v in values {
            for shift in 0..64 {
                assert_eq!(
                    v.scale_pow2(shift),
                    v * Fq::from_integer(1u128 << shift),
                    "v={} shift={shift}",
                    v.0
                );
            }
        }
        let mut acc = Fq2Acc::default();
        let mut expected = Fq2::ZERO;
        let pairs = [
            (
                Fq2([Fq(MODULUS - 1), Fq(MODULUS - 2)]),
                Fq2([Fq(MODULUS - 1), Fq(MODULUS - 1)]),
            ),
            (
                Fq2([Fq(MODULUS / 2), Fq(123456789)]),
                Fq2([Fq(987654321), Fq(MODULUS - 3)]),
            ),
            (Fq2::ONE, Fq2::ZERO),
        ];
        for _ in 0..100 {
            for &(a, b) in &pairs {
                acc.add_mul(a, b);
                expected = expected + a * b;
            }
        }
        acc.add_scaled_u64(pairs[0].0, u64::MAX);
        expected = expected + pairs[0].0.scale(u128::from(u64::MAX));
        acc.add_fq2(pairs[1].1);
        expected = expected + pairs[1].1;
        assert_eq!(acc.finish(), expected);
    }
}
