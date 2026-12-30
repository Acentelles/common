//! The masked bridge into the fixed fp64 bit sumcheck.
//!
//! Split each Pallas slot and coefficient into small digits. The verifier
//! batches the resulting bounded integer column identities in Fq² after
//! receiving the XOR-masked column sums.

use alloc::{vec, vec::Vec};
use core::ops::Range;
use ff::PrimeField;
use pasta_curves::pallas::Base as Fp;

use super::super::proof_encoding::{read_rounds, take, write_rounds};

use super::{
    bit_sumcheck::{BitChunks, Interval},
    masked_pallas,
    sumcheck::{Round, SumcheckField, eq_table, eval_round, replay},
};
use crate::{
    circuit::relation::{Packed, Relation, WordShape},
    fp64_field::{Fq2, Fq2Acc},
    multicore::{TheBestReduce, prelude::*},
    pcs::{
        Shape,
        bitz::{self, COLUMNS, LIMB_BITS, LIMBS},
    },
    transcript::Blake2sTranscript,
};

const LIMB_MASK: u64 = (1 << LIMB_BITS) - 1;
const LAST_LIMB_BITS: usize = 255 % LIMB_BITS;

impl SumcheckField for Fq2 {
    const SC_ZERO: Self = Self::ZERO;
    const SC_ONE: Self = Self::ONE;
    type Bytes = [u8; 16];

    fn encode(self) -> Self::Bytes {
        self.to_bytes()
    }

    fn decode(bytes: &mut &[u8]) -> Option<Self> {
        Self::from_bytes(&take(bytes)?)
    }

    fn challenge(transcript: &mut Blake2sTranscript) -> Self {
        Self::sample(transcript)
    }

    fn dot_round_slice(left: &[Self], right: &[Self]) -> [Self; 2] {
        const CHUNK: usize = 2048;
        #[cfg(feature = "multicore")]
        let chunks = left.par_chunks(CHUNK).zip(right.par_chunks(CHUNK));
        #[cfg(not(feature = "multicore"))]
        let chunks = left.chunks(CHUNK).zip(right.chunks(CHUNK));
        let [constant, quadratic] = chunks
            .map(|(a, b)| {
                let mut c = Fq2Acc::default();
                let mut q = Fq2Acc::default();
                let (a_pairs, a_rem) = a.as_chunks::<2>();
                let (b_pairs, b_rem) = b.as_chunks::<2>();
                for (&[a0, a1], &[b0, b1]) in a_pairs.iter().zip(b_pairs) {
                    c.add_mul(a0, b0);
                    q.add_mul(a1 - a0, b1 - b0);
                }
                if let (Some(&a0), Some(&b0)) = (a_rem.first(), b_rem.first()) {
                    c.add_mul(a0, b0);
                    q.add_mul(Self::ZERO - a0, Self::ZERO - b0);
                }
                [c, q]
            })
            .the_best_reduce(
                || [Fq2Acc::default(); 2],
                |mut a, b| {
                    a[0].merge(b[0]);
                    a[1].merge(b[1]);
                    a
                },
            );
        [constant.finish(), quadratic.finish()]
    }

    fn fold_dot_round_slice(left: &mut Vec<Self>, right: &mut Vec<Self>, at: Self) -> [Self; 2] {
        let mut constant = Fq2Acc::default();
        let mut quadratic = Fq2Acc::default();
        let len = left.len();
        let next = len.div_ceil(2);
        let interpolate = |a: Self, b: Self| a + at * (b - a);
        for i in 0..len / 4 {
            let j = 4 * i;
            let a0 = interpolate(left[j], left[j + 1]);
            let a1 = interpolate(left[j + 2], left[j + 3]);
            let b0 = interpolate(right[j], right[j + 1]);
            let b1 = interpolate(right[j + 2], right[j + 3]);
            left[2 * i] = a0;
            left[2 * i + 1] = a1;
            right[2 * i] = b0;
            right[2 * i + 1] = b1;
            constant.add_mul(a0, b0);
            quadratic.add_mul(a1 - a0, b1 - b0);
        }
        let tail = len - len % 4;
        if tail < len {
            let a0 = interpolate(
                left[tail],
                left.get(tail + 1).copied().unwrap_or(Self::ZERO),
            );
            let b0 = interpolate(
                right[tail],
                right.get(tail + 1).copied().unwrap_or(Self::ZERO),
            );
            let mut a1 = Self::ZERO;
            let mut b1 = Self::ZERO;
            if tail + 2 < len {
                a1 = interpolate(left[tail + 2], Self::ZERO);
                b1 = interpolate(right[tail + 2], Self::ZERO);
                left[tail / 2 + 1] = a1;
                right[tail / 2 + 1] = b1;
            }
            left[tail / 2] = a0;
            right[tail / 2] = b0;
            constant.add_mul(a0, b0);
            quadratic.add_mul(a1 - a0, b1 - b0);
        }
        left.truncate(next);
        right.truncate(next);
        [constant.finish(), quadratic.finish()]
    }
}

#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(in crate::proof) struct Layout {
    // Digits are consecutive within each slot, so only the counts are needed.
    limb_counts: Vec<u8>,
    chunks: BitChunks,
    column_bits: usize,
}

pub(in crate::proof) struct Proof {
    pub(in crate::proof) columns: [u64; COLUMNS],
    rounds: Vec<Round<Fq2>>,
}

pub(in crate::proof) struct Terminal {
    pub(in crate::proof) value: Fq2,
    pub(in crate::proof) point: Vec<Fq2>,
    pub(in crate::proof) weight: Fq2,
    pub(in crate::proof) round_weights: Vec<Fq2>,
    pub(in crate::proof) bridge_weights: [Fq2; COLUMNS],
}

impl Layout {
    // The weight evaluation reads one interval per limb, in order. An
    // interval left over would be silently ignored, so refuse such a
    // layout while the key is built rather than on each proof.
    fn new(
        limb_counts: Vec<u8>,
        chunks: BitChunks,
        column_bits: usize,
    ) -> Result<Self, &'static str> {
        if chunks.intervals().len() != limb_counts.iter().map(|&n| usize::from(n)).sum::<usize>() {
            return Err("fp64 limbs and bit intervals differ in number");
        }
        Ok(Self {
            limb_counts,
            chunks,
            column_bits,
        })
    }

    /// The limb count bounds the bridge columns. Size the opening with this
    /// bound before building the bit sumcheck for its final grid.
    pub(in crate::proof) fn with_opening(
        relation: &Relation,
        shape: Shape,
        pallas: masked_pallas::Layout,
    ) -> Result<(Self, bitz::Layout), &'static str> {
        let mut limb_counts = Vec::with_capacity(relation.slots.len());
        let mut words = Vec::new();
        for span in &relation.slots {
            if span.width() > LIMBS * LIMB_BITS {
                return Err("fp64 slot exceeds the limb capacity");
            }
            limb_counts.push(span.width().div_ceil(LIMB_BITS) as u8);
            for offset in (0..span.width()).step_by(LIMB_BITS) {
                words.push(
                    Interval::new(WordShape {
                        bit: span.bit() + offset,
                        width: (span.width() - offset).min(LIMB_BITS) as u8,
                    })
                    .ok_or("fp64 limb exceeds the packed interval bounds")?,
                );
            }
        }
        let bound = words.len() as u128 * u128::from(LIMB_MASK).pow(2);
        let column_bits = bound.checked_ilog2().map_or(1, |log| log as usize + 1);
        // Both the genuine and opened integer columns must fit below q.
        if column_bits > 63 {
            return Err("fp64 bridge column bound exceeds the small field");
        }
        let arithmetic_bits = relation
            .separated_binary
            .as_ref()
            .map(|placement| placement.arithmetic_bits);
        let opening = bitz::Layout::new(shape, relation.bits, pallas, column_bits, arithmetic_bits)
            .ok_or("fp64 bridge pads or product trees do not fit the witness geometry")?;
        let chunks = BitChunks::from_intervals(
            words,
            arithmetic_bits.unwrap_or(relation.bits),
            opening.shape.log_bits(),
        );
        Ok((Self::new(limb_counts, chunks, column_bits)?, opening))
    }

    #[cfg(feature = "std")]
    pub(in crate::proof) fn discard_chunk_index(&mut self) {
        self.chunks.discard_chunk_index();
    }

    /// Consecutive slots with their limbs, in runs that a worker takes whole.
    fn slot_runs(&self) -> Vec<(Range<usize>, Range<usize>)> {
        const SLOTS: usize = 2048;
        let mut limb = 0;
        self.limb_counts
            .chunks(SLOTS)
            .enumerate()
            .map(|(run, counts)| {
                let start = limb;
                limb += counts.iter().map(|&n| usize::from(n)).sum::<usize>();
                (run * SLOTS..run * SLOTS + counts.len(), start..limb)
            })
            .collect()
    }

    /// Compute the digit table and integer column sums in one parallel pass.
    fn digits_and_column_sums(
        &self,
        runs: &[(Range<usize>, Range<usize>)],
        pallas_weights: &[Fp],
        witness: &Packed,
    ) -> (Vec<[u32; LIMBS]>, [u64; COLUMNS]) {
        let mut digit_table = vec![[0u32; LIMBS]; pallas_weights.len()];
        let mut rest = digit_table.as_mut_slice();
        let mut parts = Vec::with_capacity(runs.len());
        for (slots, limbs) in runs {
            let (part, tail) = rest.split_at_mut(slots.len());
            parts.push((slots.clone(), limbs.clone(), part));
            rest = tail;
        }
        let words = self.chunks.words();
        let sums = parts
            .into_par_iter()
            .map(|(slots, limbs, digit_part)| {
                let mut sums = [0u64; COLUMNS];
                let mut limb = limbs.start;
                for (local, slot) in slots.enumerate() {
                    let count = usize::from(self.limb_counts[slot]);
                    let d = digits(&pallas_weights[slot]);
                    digit_part[local] = d;
                    if pallas_weights[slot] == Fp::SC_ZERO {
                        limb += count;
                        continue;
                    }
                    for digit in 0..count {
                        let value = witness.read(words[limb].word());
                        limb += 1;
                        if value == 0 {
                            continue;
                        }
                        let columns = &mut sums[digit..digit + LIMBS];
                        if value == 1 {
                            for (&dv, sum) in d.iter().zip(columns) {
                                *sum += u64::from(dv);
                            }
                        } else {
                            for (&dv, sum) in d.iter().zip(columns) {
                                *sum += value * u64::from(dv);
                            }
                        }
                    }
                }
                sums
            })
            .the_best_reduce(
                || [0u64; COLUMNS],
                |a, b| core::array::from_fn(|i| a[i] + b[i]),
            );
        (digit_table, sums)
    }

    /// The weight of each limb, slot by slot.
    fn limb_weights(
        &self,
        runs: &[(Range<usize>, Range<usize>)],
        digits: &[[u32; LIMBS]],
        mixes: &MixTable,
    ) -> Vec<Fq2> {
        let mut weights = vec![Fq2::ZERO; self.chunks.intervals().len()];
        let mut rest = weights.as_mut_slice();
        let mut parts = Vec::with_capacity(runs.len());
        for (slots, limbs) in runs {
            let (part, tail) = rest.split_at_mut(limbs.len());
            parts.push((slots.clone(), part));
            rest = tail;
        }
        parts.into_par_iter().for_each(|(slots, part)| {
            let mut off = 0usize;
            for slot in slots {
                let count = usize::from(self.limb_counts[slot]);
                if count == 1 {
                    part[off] = mixes.limb_weight(&digits[slot], 0);
                } else if count > 1 {
                    mixes.limb_weights_slot(&digits[slot], &mut part[off..off + count]);
                }
                off += count;
            }
        });
        weights
    }

    fn mixes(
        &self,
        columns: &[u64; COLUMNS],
        transcript: &mut Blake2sTranscript,
    ) -> Option<[Fq2; COLUMNS]> {
        if columns
            .iter()
            .any(|&column| column >= 1 << self.column_bits)
        {
            return None;
        }
        for column in columns {
            transcript.absorb_slice(&column.to_le_bytes());
        }
        Some(columns.map(|_| Fq2::sample(transcript)))
    }

    pub(in crate::proof) fn prove(
        &self,
        pallas_weights: &[Fp],
        witness: &Packed,
        column_pads: &[u64],
        masks: &[[Fq2; 2]],
        transcript: &mut Blake2sTranscript,
    ) -> Option<(Proof, Terminal)> {
        let runs = self.slot_runs();
        let (digit_table, clear) = self.digits_and_column_sums(&runs, pallas_weights, witness);
        let mask = (1 << self.column_bits) - 1;
        let columns = core::array::from_fn(|i| clear[i] ^ (column_pads[i] & mask));
        let mixes = self.mixes(&columns, transcript)?;
        let mix_table = MixTable::new(&mixes);
        let weights = self.limb_weights(&runs, &digit_table, &mix_table);
        let target = combine_columns(&clear, &mixes);
        let (rounds, point, [weight, _]) = self
            .chunks
            .prove(&weights, witness, target, transcript, masks)
            .ok()?;
        let proof = Proof { columns, rounds };
        let value = proof.rounds.iter().zip(&point).fold(
            combine_columns(&proof.columns, &mixes),
            |value, (round, &at)| eval_round(value, round.coefficients, at),
        );
        Some((proof, terminal(value, point, weight, mixes)))
    }

    pub(in crate::proof) fn verify(
        &self,
        pallas_weights: &[Fp],
        log_bits: usize,
        proof: &Proof,
        transcript: &mut Blake2sTranscript,
    ) -> Option<Terminal> {
        let mixes = self.mixes(&proof.columns, transcript)?;
        let initial = combine_columns(&proof.columns, &mixes);
        let (value, point) = replay(&proof.rounds, log_bits, initial, transcript)?;
        let weight = self.evaluate_weights(pallas_weights, &mixes, &point);
        Some(terminal(value, point, weight, mixes))
    }

    fn evaluate_weights(&self, weights: &[Fp], mixes: &[Fq2; COLUMNS], point: &[Fq2]) -> Fq2 {
        let (low, high) = point.split_at(point.len().div_ceil(2));
        let low = eq_table(low);
        let high = eq_table(high);
        let low_len = low.len();
        let low_mask = low_len - 1;
        let low_log = low_len.ilog2();
        let mut suffix = vec![Fq2::ZERO; low_len + 1];
        for (i, &value) in low.iter().enumerate().rev() {
            suffix[i] = value + suffix[i + 1].double();
        }
        // A full limb wholly inside one row has the same low-address
        // evaluation in every row. Precompute both full 20-bit limbs and
        // 15-bit terminal limbs of 255-bit slots.
        let full: Vec<_> = suffix
            .windows(LIMB_BITS + 1)
            .map(|w| w[0] - w[LIMB_BITS].scale_pow2(LIMB_BITS as u32))
            .collect();
        let last_full: Vec<_> = suffix
            .windows(LAST_LIMB_BITS + 1)
            .map(|w| w[0] - w[LAST_LIMB_BITS].scale_pow2(LAST_LIMB_BITS as u32))
            .collect();
        let mix_table = MixTable::new(mixes);
        let words = self.chunks.words();
        let max_end_bit = words
            .iter()
            .map(|interval| {
                let w = interval.word();
                w.bit + usize::from(w.width)
            })
            .max()
            .unwrap_or(0);
        let active_rows = if max_end_bit == 0 {
            1
        } else {
            (((max_end_bit - 1) >> low_log) + 1).min(high.len())
        };

        let eval_run = |slots: Range<usize>, mut limb: usize, rows: &mut [Fq2Acc]| {
            let mut slot_weights = [Fq2::ZERO; LIMBS];
            for slot in slots {
                let count = usize::from(self.limb_counts[slot]);
                if weights[slot] == Fp::SC_ZERO {
                    limb += count;
                    continue;
                }
                let d = digits(&weights[slot]);
                if count == 1 {
                    let word = words[limb].word();
                    limb += 1;
                    let weight = mix_table.limb_weight(&d, 0);
                    let mut bit = word.bit;
                    let mut remaining = usize::from(word.width);
                    if remaining == 1 {
                        rows[bit >> low_log].add_mul(weight, low[bit & low_mask]);
                        continue;
                    }
                    if remaining == LIMB_BITS
                        && let Some(&interval) = full.get(bit & low_mask)
                    {
                        rows[bit >> low_log].add_mul(weight, interval);
                        continue;
                    }
                    let mut offset = 0usize;
                    while remaining != 0 {
                        let start = bit & low_mask;
                        let len = remaining.min(low_len - start);
                        let interval = suffix[start] - suffix[start + len].scale_pow2(len as u32);
                        let interval = if offset == 0 {
                            interval
                        } else {
                            interval.scale_pow2(offset as u32)
                        };
                        rows[bit >> low_log].add_mul(weight, interval);
                        bit += len;
                        remaining -= len;
                        offset += len;
                    }
                    continue;
                }
                mix_table.limb_weights_slot(&d, &mut slot_weights[..count]);
                for &weight in &slot_weights[..count] {
                    let word = words[limb].word();
                    limb += 1;
                    let mut bit = word.bit;
                    let mut remaining = usize::from(word.width);
                    if remaining == 1 {
                        rows[bit >> low_log].add_mul(weight, low[bit & low_mask]);
                        continue;
                    }
                    if remaining == LIMB_BITS
                        && let Some(&interval) = full.get(bit & low_mask)
                    {
                        rows[bit >> low_log].add_mul(weight, interval);
                        continue;
                    }
                    if remaining == LAST_LIMB_BITS
                        && let Some(&interval) = last_full.get(bit & low_mask)
                    {
                        rows[bit >> low_log].add_mul(weight, interval);
                        continue;
                    }
                    let mut offset = 0usize;
                    while remaining != 0 {
                        let start = bit & low_mask;
                        let len = remaining.min(low_len - start);
                        let interval = suffix[start] - suffix[start + len].scale_pow2(len as u32);
                        let interval = if offset == 0 {
                            interval
                        } else {
                            interval.scale_pow2(offset as u32)
                        };
                        rows[bit >> low_log].add_mul(weight, interval);
                        bit += len;
                        remaining -= len;
                        offset += len;
                    }
                }
            }
        };

        let finish_rows = |rows: &[Fq2Acc]| -> Fq2Acc {
            let mut total = Fq2Acc::default();
            for (&h, &row) in high[..active_rows].iter().zip(rows) {
                total.add_mul(h, row.finish());
            }
            total
        };

        #[cfg(feature = "multicore")]
        let res = if self.limb_counts.len() >= 4096 && crate::multicore::current_num_threads() > 1 {
            let threads = crate::multicore::current_num_threads();
            let slots_per_task = self.limb_counts.len().div_ceil(threads);
            let mut tasks = Vec::with_capacity(threads);
            let mut limb = 0usize;
            for (chunk_idx, counts) in self.limb_counts.chunks(slots_per_task).enumerate() {
                let start_slot = chunk_idx * slots_per_task;
                let start_limb = limb;
                limb += counts.iter().map(|&n| usize::from(n)).sum::<usize>();
                tasks.push((start_slot..start_slot + counts.len(), start_limb));
            }
            let total = tasks
                .into_par_iter()
                .map(|(slots, start_limb)| {
                    let mut rows = vec![Fq2Acc::default(); active_rows];
                    eval_run(slots, start_limb, &mut rows);
                    finish_rows(&rows)
                })
                .reduce(Fq2Acc::default, |mut a, b| {
                    a.merge(b);
                    a
                });
            total.finish()
        } else {
            let mut rows = vec![Fq2Acc::default(); active_rows];
            eval_run(0..self.limb_counts.len(), 0, &mut rows);
            finish_rows(&rows).finish()
        };
        #[cfg(not(feature = "multicore"))]
        let res = {
            let mut rows = vec![Fq2Acc::default(); active_rows];
            eval_run(0..self.limb_counts.len(), 0, &mut rows);
            finish_rows(&rows).finish()
        };
        res
    }
}

const _: () = assert!(LIMB_BITS == 20 && LIMBS == 13 && COLUMNS == 2 * LIMBS - 1);

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const MIX_TABLE_LEN: usize = COLUMNS + 3;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const _: () = assert!(MIX_TABLE_LEN > COLUMNS);

struct MixTable {
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    raw: [[u64; 2]; COLUMNS],
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    lo0: [u32; MIX_TABLE_LEN],
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    hi0: [u32; MIX_TABLE_LEN],
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    lo1: [u32; MIX_TABLE_LEN],
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    hi1: [u32; MIX_TABLE_LEN],
}

impl MixTable {
    fn new(mixes: &[Fq2; COLUMNS]) -> Self {
        let raw = mixes.map(Fq2::raw_coordinates);
        Self {
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            raw,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            lo0: core::array::from_fn(|i| raw.get(i).map_or(0, |r| r[0] as u32)),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            hi0: core::array::from_fn(|i| raw.get(i).map_or(0, |r| (r[0] >> 32) as u32)),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            lo1: core::array::from_fn(|i| raw.get(i).map_or(0, |r| r[1] as u32)),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            hi1: core::array::from_fn(|i| raw.get(i).map_or(0, |r| (r[1] >> 32) as u32)),
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[allow(unsafe_code)]
    #[inline(always)]
    unsafe fn dot_loaded(
        &self,
        d0: core::arch::aarch64::uint32x4_t,
        d1: core::arch::aarch64::uint32x4_t,
        d2: core::arch::aarch64::uint32x4_t,
        d3_lo: core::arch::aarch64::uint32x2_t,
        start: usize,
    ) -> Fq2 {
        use core::arch::aarch64::*;
        // SAFETY: Caller asserts `start + LIMBS <= COLUMNS`. Since `LIMBS == 13`
        // and `MIX_TABLE_LEN == COLUMNS + 3 == 28`, loads at `start + 0`,
        // `start + 4`, `start + 8` read up to `start + 11 < 25` and the 2-element
        // load at `start + 12` reads `start + 12..start + 14 <= 26 < 28`.
        unsafe {
            let p_lo0 = self.lo0.as_ptr().add(start);
            let p_hi0 = self.hi0.as_ptr().add(start);
            let p_lo1 = self.lo1.as_ptr().add(start);
            let p_hi1 = self.hi1.as_ptr().add(start);

            let m_lo0 = vld1q_u32(p_lo0);
            let m_hi0 = vld1q_u32(p_hi0);
            let m_lo1 = vld1q_u32(p_lo1);
            let m_hi1 = vld1q_u32(p_hi1);
            let d0_lo = vget_low_u32(d0);
            let mut acc_lo0 = vmull_u32(d0_lo, vget_low_u32(m_lo0));
            let mut acc_hi0 = vmull_u32(d0_lo, vget_low_u32(m_hi0));
            let mut acc_lo1 = vmull_u32(d0_lo, vget_low_u32(m_lo1));
            let mut acc_hi1 = vmull_u32(d0_lo, vget_low_u32(m_hi1));
            acc_lo0 = vmlal_high_u32(acc_lo0, d0, m_lo0);
            acc_hi0 = vmlal_high_u32(acc_hi0, d0, m_hi0);
            acc_lo1 = vmlal_high_u32(acc_lo1, d0, m_lo1);
            acc_hi1 = vmlal_high_u32(acc_hi1, d0, m_hi1);

            let m_lo0 = vld1q_u32(p_lo0.add(4));
            let m_hi0 = vld1q_u32(p_hi0.add(4));
            let m_lo1 = vld1q_u32(p_lo1.add(4));
            let m_hi1 = vld1q_u32(p_hi1.add(4));
            let d1_lo = vget_low_u32(d1);
            acc_lo0 = vmlal_u32(acc_lo0, d1_lo, vget_low_u32(m_lo0));
            acc_hi0 = vmlal_u32(acc_hi0, d1_lo, vget_low_u32(m_hi0));
            acc_lo1 = vmlal_u32(acc_lo1, d1_lo, vget_low_u32(m_lo1));
            acc_hi1 = vmlal_u32(acc_hi1, d1_lo, vget_low_u32(m_hi1));
            acc_lo0 = vmlal_high_u32(acc_lo0, d1, m_lo0);
            acc_hi0 = vmlal_high_u32(acc_hi0, d1, m_hi0);
            acc_lo1 = vmlal_high_u32(acc_lo1, d1, m_lo1);
            acc_hi1 = vmlal_high_u32(acc_hi1, d1, m_hi1);

            let m_lo0 = vld1q_u32(p_lo0.add(8));
            let m_hi0 = vld1q_u32(p_hi0.add(8));
            let m_lo1 = vld1q_u32(p_lo1.add(8));
            let m_hi1 = vld1q_u32(p_hi1.add(8));
            let d2_lo = vget_low_u32(d2);
            acc_lo0 = vmlal_u32(acc_lo0, d2_lo, vget_low_u32(m_lo0));
            acc_hi0 = vmlal_u32(acc_hi0, d2_lo, vget_low_u32(m_hi0));
            acc_lo1 = vmlal_u32(acc_lo1, d2_lo, vget_low_u32(m_lo1));
            acc_hi1 = vmlal_u32(acc_hi1, d2_lo, vget_low_u32(m_hi1));
            acc_lo0 = vmlal_high_u32(acc_lo0, d2, m_lo0);
            acc_hi0 = vmlal_high_u32(acc_hi0, d2, m_hi0);
            acc_lo1 = vmlal_high_u32(acc_lo1, d2, m_lo1);
            acc_hi1 = vmlal_high_u32(acc_hi1, d2, m_hi1);

            acc_lo0 = vmlal_u32(acc_lo0, d3_lo, vld1_u32(p_lo0.add(12)));
            acc_hi0 = vmlal_u32(acc_hi0, d3_lo, vld1_u32(p_hi0.add(12)));
            acc_lo1 = vmlal_u32(acc_lo1, d3_lo, vld1_u32(p_lo1.add(12)));
            acc_hi1 = vmlal_u32(acc_hi1, d3_lo, vld1_u32(p_hi1.add(12)));

            let pair0 = vpaddq_u64(acc_lo0, acc_hi0);
            let pair1 = vpaddq_u64(acc_lo1, acc_hi1);
            Fq2::from_shifted_u64s(
                vgetq_lane_u64::<0>(pair0),
                vgetq_lane_u64::<1>(pair0),
                vgetq_lane_u64::<0>(pair1),
                vgetq_lane_u64::<1>(pair1),
            )
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[allow(unsafe_code)]
    #[inline(always)]
    fn limb_weight(&self, digits: &[u32; LIMBS], start: usize) -> Fq2 {
        use core::arch::aarch64::*;
        assert!(start + LIMBS <= COLUMNS);
        // SAFETY: `digits` has `LIMBS == 13` elements; `d0..d2` read indices
        // `0..12`, `digits[12]` is lane 0 of `d3_lo`, and `start + LIMBS <= COLUMNS`.
        unsafe {
            let d_ptr = digits.as_ptr();
            let d0 = vld1q_u32(d_ptr);
            let d1 = vld1q_u32(d_ptr.add(4));
            let d2 = vld1q_u32(d_ptr.add(8));
            let d3_lo = vset_lane_u32::<0>(digits[12], vdup_n_u32(0));
            self.dot_loaded(d0, d1, d2, d3_lo, start)
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[allow(unsafe_code)]
    #[inline]
    fn limb_weights_slot(&self, digits: &[u32; LIMBS], out: &mut [Fq2]) {
        use core::arch::aarch64::*;
        assert!(out.len() <= LIMBS);
        // SAFETY: `out.len() <= LIMBS == 13` and `COLUMNS == 25 == 2 * LIMBS - 1`,
        // so every `start < out.len()` satisfies `start + LIMBS <= COLUMNS`.
        unsafe {
            let d_ptr = digits.as_ptr();
            let d0 = vld1q_u32(d_ptr);
            let d1 = vld1q_u32(d_ptr.add(4));
            let d2 = vld1q_u32(d_ptr.add(8));
            let d3_lo = vset_lane_u32::<0>(digits[12], vdup_n_u32(0));
            for (start, slot) in out.iter_mut().enumerate() {
                *slot = self.dot_loaded(d0, d1, d2, d3_lo, start);
            }
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline(always)]
    fn limb_weight(&self, digits: &[u32; LIMBS], start: usize) -> Fq2 {
        let mut w0 = 0u128;
        let mut w1 = 0u128;
        for (&digit, mix) in digits.iter().zip(&self.raw[start..start + LIMBS]) {
            let d = u128::from(digit);
            w0 += d * u128::from(mix[0]);
            w1 += d * u128::from(mix[1]);
        }
        Fq2::from_coordinates([w0, w1])
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline]
    fn limb_weights_slot(&self, digits: &[u32; LIMBS], out: &mut [Fq2]) {
        for (start, slot) in out.iter_mut().enumerate() {
            *slot = self.limb_weight(digits, start);
        }
    }
}

fn terminal(value: Fq2, point: Vec<Fq2>, weight: Fq2, mixes: [Fq2; COLUMNS]) -> Terminal {
    let mut round_weights = vec![Fq2::ZERO; 2 * point.len()];
    let mut suffix = Fq2::ONE;
    for (&at, pair) in point.iter().zip(round_weights.as_chunks_mut::<2>().0).rev() {
        pair[0] = suffix * (Fq2::ONE - at.double());
        pair[1] = suffix * at * (at - Fq2::ONE);
        suffix = suffix * at;
    }
    let bridge_weights = mixes.map(|mix| Fq2::ZERO - suffix * mix);
    Terminal {
        value,
        point,
        weight,
        round_weights,
        bridge_weights,
    }
}

fn combine_columns(columns: &[u64; COLUMNS], mixes: &[Fq2; COLUMNS]) -> Fq2 {
    columns
        .iter()
        .zip(mixes)
        .fold(Fq2::ZERO, |sum, (&column, &mix)| {
            sum + mix.scale(u128::from(column))
        })
}

impl Proof {
    pub(in crate::proof) fn encoded_len(log_bits: usize) -> usize {
        let round = 2 * size_of::<<Fq2 as SumcheckField>::Bytes>() + size_of::<u64>();
        size_of::<[u64; COLUMNS]>() + log_bits * round
    }

    pub(in crate::proof) fn write(&self, out: &mut Vec<u8>) {
        for &column in &self.columns {
            out.extend_from_slice(&column.to_le_bytes());
        }
        write_rounds(out, &self.rounds);
    }

    pub(in crate::proof) fn read(mut input: &[u8], log_bits: usize) -> Option<Self> {
        let mut columns = [0; COLUMNS];
        for column in &mut columns {
            *column = u64::from_le_bytes(take(&mut input)?);
        }
        let rounds = read_rounds(&mut input, log_bits)?;
        input.is_empty().then_some(Self { columns, rounds })
    }
}

#[inline]
fn digits(value: &Fp) -> [u32; LIMBS] {
    if *value == Fp::SC_ZERO {
        return [0; LIMBS];
    }
    let repr = value.to_repr();
    let (chunks, _) = repr.as_ref().as_chunks::<8>();
    let w0 = u64::from_le_bytes(chunks[0]);
    let w1 = u64::from_le_bytes(chunks[1]);
    let w2 = u64::from_le_bytes(chunks[2]);
    let w3 = u64::from_le_bytes(chunks[3]);
    [
        (w0 & LIMB_MASK) as u32,
        ((w0 >> 20) & LIMB_MASK) as u32,
        ((w0 >> 40) & LIMB_MASK) as u32,
        (((w0 >> 60) | (w1 << 4)) & LIMB_MASK) as u32,
        ((w1 >> 16) & LIMB_MASK) as u32,
        ((w1 >> 36) & LIMB_MASK) as u32,
        (((w1 >> 56) | (w2 << 8)) & LIMB_MASK) as u32,
        ((w2 >> 12) & LIMB_MASK) as u32,
        ((w2 >> 32) & LIMB_MASK) as u32,
        (((w2 >> 52) | (w3 << 12)) & LIMB_MASK) as u32,
        ((w3 >> 8) & LIMB_MASK) as u32,
        ((w3 >> 28) & LIMB_MASK) as u32,
        ((w3 >> 48) & LIMB_MASK) as u32,
    ]
}

#[test]
fn mix_table_limb_weight_matches_scalar_formula() {
    use crate::fp64_field::MODULUS;
    let mixes: [Fq2; COLUMNS] = core::array::from_fn(|i| {
        Fq2::from_coordinates([
            u128::from(MODULUS - 1 - (i as u64) * 97),
            u128::from(0x1234_5678_9abc_def0_u64.wrapping_mul(i as u64 + 1) % MODULUS),
        ])
    });
    let table = MixTable::new(&mixes);
    for digits in [
        [0u32; LIMBS],
        [LIMB_MASK as u32; LIMBS],
        core::array::from_fn(|i| (i as u32 * 131_071 + 17) & LIMB_MASK as u32),
    ] {
        for start in 0..LIMBS {
            let expected = digits.iter().enumerate().fold(Fq2::ZERO, |acc, (k, &d)| {
                acc + mixes[start + k].scale(u128::from(d))
            });
            assert_eq!(table.limb_weight(&digits, start), expected, "start={start}");
        }
    }
}

#[test]
fn digits_cover_every_pallas_bit() {
    let mut value = Fp::from(1);
    for bit in 0..Fp::NUM_BITS as usize {
        let mut expected = [0; LIMBS];
        expected[bit / LIMB_BITS] = 1 << (bit % LIMB_BITS);
        assert_eq!(digits(&value), expected);
        value = value.double();
    }
}

#[test]
fn streamed_limb_weights_match_individual_bits_across_row_boundaries() {
    let mixes = std::array::from_fn(|i| Fq2::from_coordinates([i as u128 + 1, 19]));
    let weights = [-Fp::from(15), Fp::from(42), Fp::from(0)];
    for log in [6, 9, 10] {
        let point: Vec<_> = (0..log)
            .map(|i| Fq2::from_coordinates([17, i as u128 + 3]))
            .collect();
        let eq = eq_table(&point);
        let mut expected = Fq2::ZERO;
        let mut words = Vec::new();
        for (slot, digit, bit, width) in
            [(0, 0, 0, 20), (0, 1, 20, 20), (1, 0, 41, 17), (2, 0, 60, 1)]
        {
            let weight = digits(&weights[slot])
                .into_iter()
                .enumerate()
                .fold(Fq2::ZERO, |sum, (i, d)| {
                    sum + mixes[digit + i].scale(u128::from(d))
                });
            for k in 0..width {
                expected = expected + (eq[bit + k] * weight).scale(1 << k);
            }
            words.push(
                Interval::new(WordShape {
                    bit,
                    width: width as u8,
                })
                .unwrap(),
            );
        }
        let layout = Layout {
            limb_counts: vec![2, 1, 1],
            chunks: BitChunks::from_intervals(words, 61, log),
            column_bits: 40,
        };
        assert_eq!(layout.evaluate_weights(&weights, &mixes, &point), expected);
    }
}

#[test]
fn layout_refuses_intervals_the_limbs_leave_over() {
    let words: Vec<_> = [(0, 20), (20, 20), (41, 17)]
        .into_iter()
        .map(|(bit, width)| Interval::new(WordShape { bit, width }).unwrap())
        .collect();
    let chunks = || BitChunks::from_intervals(words.clone(), 61, 6);
    assert!(Layout::new(vec![2, 1], chunks(), 40).is_ok());
    assert_eq!(
        Layout::new(vec![2], chunks(), 40).err(),
        Some("fp64 limbs and bit intervals differ in number")
    );
}
