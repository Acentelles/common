//! Packed witness bit sumcheck kernels for the fp64 proof.

use alloc::{vec, vec::Vec};
#[cfg(test)]
use ff::PrimeField;
#[cfg(test)]
use pasta_curves::pallas::Base as Fp;

use super::sumcheck::{
    Sumcheck, SumcheckField, eq_table, eval_round, fold_dot_round, prove_dot_with, prove_round,
};
#[cfg(feature = "multicore")]
use crate::multicore::prelude::*;
use crate::{
    circuit::relation::{Packed, WordShape},
    fp64_field::{Fq2, Fq2Acc},
    multicore::TheBestReduce,
    pcs::MAX_WITNESS_LOG,
    transcript::Blake2sTranscript,
};

const CHUNK_LOG: usize = 18;
const CHUNK_BITS: usize = 1 << CHUNK_LOG;
// Fold at most 32 bits per group before building the dense tables.
const MAX_PACKED_ROUNDS: usize = 5;

/// The witness grid fits in 25 address bits. The remaining bits hold a word width.
#[derive(Clone, Copy)]
#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(super) struct Interval(u32);

impl Interval {
    const ADDRESS_MASK: u32 = (1 << MAX_WITNESS_LOG) - 1;

    pub(super) fn new(word: WordShape) -> Option<Self> {
        (word.bit <= Self::ADDRESS_MASK as usize && (1..=64).contains(&word.width)).then_some(Self(
            (word.bit as u32) | (u32::from(word.width) << MAX_WITNESS_LOG),
        ))
    }

    fn bit(self) -> usize {
        (self.0 & Self::ADDRESS_MASK) as usize
    }

    pub(super) fn word(self) -> WordShape {
        WordShape {
            bit: self.bit(),
            width: (self.0 >> MAX_WITNESS_LOG) as u8,
        }
    }
}

/// The indices of `words` in the order of their first bits. Words with the
/// same first bit keep the order of their indices.
///
/// A first bit is an address of [`MAX_WITNESS_LOG`] bits, so the words are
/// placed by one half of it and then by the other, which is a few passes
/// over them where a comparison sort makes about twenty.
fn order_by_bit(words: &[Interval]) -> Vec<u32> {
    const DIGIT_BITS: usize = MAX_WITNESS_LOG.div_ceil(2);
    const DIGITS: usize = 1 << DIGIT_BITS;
    let mut order: Vec<u32> = (0..words.len() as u32).collect();
    let last = words.iter().map(|word| word.bit()).max().unwrap_or(0);
    let mut placed = vec![0; order.len()];
    for shift in [0, DIGIT_BITS] {
        // The low half orders the words when no first bit has a high half.
        if shift != 0 && last >> shift == 0 {
            break;
        }
        let digit = |index: u32| (words[index as usize].bit() >> shift) & (DIGITS - 1);
        // Where the words of each digit begin, after those of the digits
        // below it.
        let mut starts = vec![0u32; DIGITS + 1];
        for &index in &order {
            starts[digit(index) + 1] += 1;
        }
        for digit in 1..starts.len() {
            starts[digit] += starts[digit - 1];
        }
        for &index in &order {
            let start = &mut starts[digit(index)];
            placed[*start as usize] = index;
            *start += 1;
        }
        core::mem::swap(&mut order, &mut placed);
    }
    order
}

/// Run the early rounds over packed words, then materialize the smaller
/// folded tables in independent chunks.
#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(super) struct BitChunks {
    words: Vec<Interval>,
    order: Vec<u32>,
    offsets: Vec<core::ops::Range<usize>>,
    log: usize,
}

impl BitChunks {
    pub(super) fn from_intervals(mut words: Vec<Interval>, bits: usize, log: usize) -> Self {
        let live = bits.max(1 + (1 << (log - 1)));
        words.shrink_to_fit();
        let order = order_by_bit(&words);
        let offsets = (0..live.div_ceil(CHUNK_BITS))
            .map(|chunk| {
                let start = chunk * CHUNK_BITS;
                let end = start + CHUNK_BITS;
                let preceding = start.saturating_sub(63);
                let first = order.partition_point(|&i| words[i as usize].bit() < preceding);
                let last = order.partition_point(|&i| words[i as usize].bit() < end);
                first..last
            })
            .collect();
        Self {
            words,
            order,
            offsets,
            log,
        }
    }

    pub(super) fn words(&self) -> &[Interval] {
        &self.words
    }

    pub(super) fn intervals(&self) -> impl ExactSizeIterator<Item = WordShape> + '_ {
        self.words.iter().copied().map(Interval::word)
    }

    // The verifier reads the intervals in slot order. Only the prover visits
    // them by chunk.
    #[cfg(feature = "std")]
    pub(super) fn discard_chunk_index(&mut self) {
        self.order = Vec::new();
        self.offsets = Vec::new();
    }

    fn first_round<S: PackedField>(&self, coefficients: &[S], witness: &Packed) -> [S; 2] {
        const EVEN: u64 = 0x5555_5555_5555_5555;
        const CHUNK: usize = 2048;
        // For the quadratic term, each weight at i is multiplied by
        // b_i - b_(i xor 1). Word reads batch these sums on the packed bits.
        #[cfg(feature = "multicore")]
        let chunks = self
            .words
            .par_chunks(CHUNK)
            .zip(coefficients.par_chunks(CHUNK));
        #[cfg(not(feature = "multicore"))]
        let chunks = self.words.chunks(CHUNK).zip(coefficients.chunks(CHUNK));
        let [constant, quadratic] = chunks
            .map(|(words, coeffs)| {
                let mut c = S::Acc::default();
                let mut q = S::Acc::default();
                for (&interval, &weight) in words.iter().zip(coeffs) {
                    if S::SKIP_ZERO && weight == S::SC_ZERO {
                        continue;
                    }
                    let word = interval.word();
                    if word.width == 1 {
                        let bit = witness.bit(word.bit);
                        let adjacent = witness.bit(word.bit ^ 1);
                        if word.bit.is_multiple_of(2) && bit {
                            S::acc_add(&mut c, weight);
                        }
                        match (bit, adjacent) {
                            (true, false) => S::acc_add(&mut q, weight),
                            (false, true) => S::acc_add(&mut q, S::SC_ZERO - weight),
                            _ => {}
                        }
                        continue;
                    }
                    let value = witness.read(word);
                    let adjacent = read_swapped(witness, word);
                    let even = if word.bit.is_multiple_of(2) {
                        EVEN
                    } else {
                        !EVEN
                    };
                    let v_even = value & even;
                    if v_even != 0 {
                        S::acc_add_scaled_u64(&mut c, weight, v_even);
                    }
                    if value > adjacent {
                        S::acc_add_scaled_u64(&mut q, weight, value - adjacent);
                    } else if adjacent > value {
                        S::acc_add_scaled_u64(&mut q, S::SC_ZERO - weight, adjacent - value);
                    }
                }
                [c, q]
            })
            .the_best_reduce(
                || [S::Acc::default(), S::Acc::default()],
                |mut a, b| {
                    S::acc_merge(&mut a[0], b[0]);
                    S::acc_merge(&mut a[1], b[1]);
                    a
                },
            );
        [S::acc_finish(constant), S::acc_finish(quadratic)]
    }

    fn packed_round<S: PackedField>(
        &self,
        coefficients: &[S],
        witness: &Packed,
        fold: &ChunkFold<S>,
    ) -> [S; 2] {
        const CHUNK: usize = 2048;
        let width = fold.width;
        let pair_width = 2 * width;
        let tables = fold.aligned_round_tables();
        let boundaries = BoundaryResponses::new(fold);
        let p0 = &fold.patterns[0];
        let eq = &fold.eq;
        let width_mask = u64::MAX >> (64 - width);
        let pair_mask = u64::MAX >> (64 - pair_width);
        let pair_round_bits = |word, start, bits: u64| match &boundaries {
            Some(responses) => responses.round_bits(word, start, bits as usize),
            None => fold.pair_round_bits(word, start, bits),
        };

        // Add each word's weight contribution independently. The round
        // coefficients are linear in these weights, including overlapping views.
        #[cfg(feature = "multicore")]
        let chunks = self
            .words
            .par_chunks(CHUNK)
            .zip(coefficients.par_chunks(CHUNK));
        #[cfg(not(feature = "multicore"))]
        let chunks = self.words.chunks(CHUNK).zip(coefficients.chunks(CHUNK));
        let [constant, quadratic] = chunks
            .map(|(words, coeffs)| {
                let mut c_acc = S::Acc::default();
                let mut q_acc = S::Acc::default();
                for (&interval, &coefficient) in words.iter().zip(coeffs) {
                    if S::SKIP_ZERO && coefficient == S::SC_ZERO {
                        continue;
                    }
                    let word = interval.word();
                    if word.width == 1 {
                        let bits = witness.read(WordShape {
                            bit: word.bit & !(pair_width - 1),
                            width: pair_width as u8,
                        });
                        if bits == 0 {
                            continue;
                        }
                        let left_bits = bits & width_mask;
                        let right_bits = bits >> width;
                        let left = if width <= 8 {
                            p0[left_bits as usize]
                        } else if left_bits == 0 {
                            S::SC_ZERO
                        } else {
                            fold.value(left_bits)
                        };
                        let right = if width <= 8 {
                            p0[right_bits as usize]
                        } else if right_bits == 0 {
                            S::SC_ZERO
                        } else {
                            fold.value(right_bits)
                        };
                        let weight = coefficient * eq[word.bit & (width - 1)];
                        if word.bit & width == 0 {
                            if left_bits != 0 {
                                S::acc_add_mul(&mut c_acc, weight, left);
                            }
                            if left_bits != right_bits {
                                S::acc_add_mul(&mut q_acc, weight, left - right);
                            }
                        } else if left_bits != right_bits {
                            S::acc_add_mul(&mut q_acc, weight, right - left);
                        }
                        continue;
                    }
                    let end = word.bit + usize::from(word.width);
                    let first = word.bit / pair_width;
                    let last = (end - 1) / pair_width;
                    let aligned_start = word.bit.next_multiple_of(pair_width);
                    let aligned_end = end - end % pair_width;
                    let span_start = first * pair_width;
                    let span_width = (last - first + 1) * pair_width;
                    let mut constant = S::SC_ZERO;
                    let mut quadratic = S::SC_ZERO;
                    if span_width <= 64 {
                        let all_bits = witness.read(WordShape {
                            bit: span_start,
                            width: span_width as u8,
                        });
                        if all_bits == 0 {
                            continue;
                        }
                        if aligned_start < aligned_end {
                            let aligned_width = aligned_end - aligned_start;
                            let aligned_mask = if aligned_width == 64 {
                                u64::MAX
                            } else {
                                (1u64 << aligned_width) - 1
                            };
                            let bits = (all_bits >> (aligned_start - span_start)) & aligned_mask;
                            if bits != 0 {
                                for (table, byte) in tables[..aligned_width.div_ceil(8)]
                                    .iter()
                                    .zip(bits.to_le_bytes())
                                {
                                    if byte != 0 {
                                        let [a, b] = table[usize::from(byte)];
                                        constant = constant + a;
                                        quadratic = quadratic + b;
                                    }
                                }
                                if aligned_start != word.bit {
                                    let shift = (aligned_start - word.bit) as u32;
                                    constant = constant.scale_pow2(shift);
                                    quadratic = quadratic.scale_pow2(shift);
                                }
                            }
                        }
                        if word.bit != aligned_start {
                            let b0 = all_bits & pair_mask;
                            if b0 != 0 {
                                let [a, b] = pair_round_bits(word, span_start, b0);
                                constant = constant + a;
                                quadratic = quadratic + b;
                            }
                        }
                        if end != aligned_end && (first != last || word.bit == aligned_start) {
                            let blast = (all_bits >> ((last - first) * pair_width)) & pair_mask;
                            if blast != 0 {
                                let [a, b] = pair_round_bits(word, last * pair_width, blast);
                                constant = constant + a;
                                quadratic = quadratic + b;
                            }
                        }
                    } else {
                        if aligned_start < aligned_end {
                            let aligned_width = aligned_end - aligned_start;
                            let bits = witness.read(WordShape {
                                bit: aligned_start,
                                width: aligned_width as u8,
                            });
                            if bits != 0 {
                                for (table, byte) in tables[..aligned_width.div_ceil(8)]
                                    .iter()
                                    .zip(bits.to_le_bytes())
                                {
                                    if byte != 0 {
                                        let [a, b] = table[usize::from(byte)];
                                        constant = constant + a;
                                        quadratic = quadratic + b;
                                    }
                                }
                                if aligned_start != word.bit {
                                    let shift = (aligned_start - word.bit) as u32;
                                    constant = constant.scale_pow2(shift);
                                    quadratic = quadratic.scale_pow2(shift);
                                }
                            }
                        }
                        // Boundary pairs use only the bits in the word for the weights
                        // and the whole pair for the witness evaluations.
                        if word.bit != aligned_start {
                            let b0 = witness.read(WordShape {
                                bit: span_start,
                                width: pair_width as u8,
                            });
                            if b0 != 0 {
                                let [a, b] = pair_round_bits(word, span_start, b0);
                                constant = constant + a;
                                quadratic = quadratic + b;
                            }
                        }
                        if end != aligned_end && (first != last || word.bit == aligned_start) {
                            let blast = witness.read(WordShape {
                                bit: last * pair_width,
                                width: pair_width as u8,
                            });
                            if blast != 0 {
                                let [a, b] = pair_round_bits(word, last * pair_width, blast);
                                constant = constant + a;
                                quadratic = quadratic + b;
                            }
                        }
                    }
                    if !S::SKIP_ZERO || constant != S::SC_ZERO {
                        S::acc_add_mul(&mut c_acc, coefficient, constant);
                    }
                    if !S::SKIP_ZERO || quadratic != S::SC_ZERO {
                        S::acc_add_mul(&mut q_acc, coefficient, quadratic);
                    }
                }
                [c_acc, q_acc]
            })
            .the_best_reduce(
                || [S::Acc::default(), S::Acc::default()],
                |mut a, b| {
                    S::acc_merge(&mut a[0], b[0]);
                    S::acc_merge(&mut a[1], b[1]);
                    a
                },
            );
        [S::acc_finish(constant), S::acc_finish(quadratic)]
    }

    fn fold_into<S: PackedField>(
        &self,
        chunk: usize,
        coefficients: &[S],
        witness: &Packed,
        fold: &ChunkFold<S>,
        weights: &mut [S],
        values: &mut [S],
    ) -> [S::Acc; 2] {
        let start = chunk * CHUNK_BITS;
        let end = start + CHUNK_BITS;
        let width = fold.width;
        for &index in &self.order[self.offsets[chunk].clone()] {
            let index = index as usize;
            let word = self.words[index].word();
            let lo = word.bit.max(start);
            let hi = (word.bit + usize::from(word.width)).min(end);
            if lo < hi {
                let first = (lo - start) / width;
                let last = (hi - 1 - start) / width;
                let coefficient = coefficients[index];
                if S::SKIP_ZERO && coefficient == S::SC_ZERO {
                    continue;
                }
                for (i, weight) in weights[first..=last].iter_mut().enumerate() {
                    *weight = *weight
                        + coefficient * fold.group_weight(word, start + (first + i) * width);
                }
            }
        }
        let mask = u64::MAX >> (64 - width);
        let word_end = (end / 64).min(witness.words.len());
        let words = &witness.words[start / 64..word_end];
        for (output, &word) in values.chunks_exact_mut(64 / width).zip(words) {
            if word == 0 {
                continue;
            }
            for (i, value) in output.iter_mut().enumerate() {
                let bits = (word >> (i * width)) & mask;
                if bits != 0 {
                    *value = fold.value(bits);
                }
            }
        }
        // Compute the first dense round's contribution while this chunk is L1/L2-hot.
        let mut c = S::Acc::default();
        let mut q = S::Acc::default();
        let (a_pairs, a_rem) = weights.as_chunks::<2>();
        let (b_pairs, b_rem) = values.as_chunks::<2>();
        for (&[a0, a1], &[b0, b1]) in a_pairs.iter().zip(b_pairs) {
            S::acc_add_mul(&mut c, a0, b0);
            S::acc_add_mul(&mut q, a1 - a0, b1 - b0);
        }
        if let (Some(&a0), Some(&b0)) = (a_rem.first(), b_rem.first()) {
            S::acc_add_mul(&mut c, a0, b0);
            S::acc_add_mul(&mut q, S::SC_ZERO - a0, S::SC_ZERO - b0);
        }
        [c, q]
    }

    pub(super) fn prove<S: PackedField>(
        &self,
        coefficients: &[S],
        witness: &Packed,
        mut claim: S,
        transcript: &mut Blake2sTranscript,
        masks: &[[S; 2]],
    ) -> Result<Sumcheck<S>, &'static str> {
        assert!(masks.is_empty() || masks.len() == self.log);
        let message = |round: usize, [constant, quadratic]: [S; 2]| {
            let [a, b] = masks.get(round).copied().unwrap_or([S::SC_ZERO; 2]);
            [constant + a, quadratic + b]
        };
        // Find the active prefix of chunks where either a word or a witness bit
        // is nonzero. All higher chunks are identically zero in both tables.
        let last_word_chunk = self
            .offsets
            .iter()
            .rposition(|range| !range.is_empty())
            .map_or(0, |i| i + 1);
        let last_witness_word = witness
            .words
            .iter()
            .rposition(|&w| w != 0)
            .map_or(0, |i| i + 1);
        let last_witness_chunk = (last_witness_word * 64).div_ceil(CHUNK_BITS);
        debug_assert!(!self.offsets.is_empty() && last_witness_chunk <= self.offsets.len());
        let active_chunks = last_word_chunk
            .max(last_witness_chunk)
            .clamp(1, self.offsets.len());
        let active_bits = (active_chunks * CHUNK_BITS).min(1 << self.log);
        let active_log = active_bits.next_power_of_two().ilog2() as usize;

        let low_rounds = if crate::lowmem::active() {
            MAX_PACKED_ROUNDS.min(self.log)
        } else {
            active_log
                .saturating_sub(S::DENSE_LOG)
                .clamp(1, MAX_PACKED_ROUNDS.min(self.log))
        };
        let first = self.first_round(coefficients, witness);
        let (round, at) = prove_round(message(0, first), transcript);
        claim = eval_round(claim, first, at);
        let mut rounds = vec![round];
        let mut point = vec![at];
        for i in 1..low_rounds {
            let fold = ChunkFold::new(&point);
            let coefficients = self.packed_round(coefficients, witness, &fold);
            let (round, at) = prove_round(message(i, coefficients), transcript);
            claim = eval_round(claim, coefficients, at);
            rounds.push(round);
            point.push(at);
        }
        let fold = ChunkFold::new(&point);
        let len = CHUNK_BITS / fold.width;
        let mut left = vec![S::SC_ZERO; len * active_chunks];
        let mut right = vec![S::SC_ZERO; left.len()];
        #[cfg(feature = "multicore")]
        let chunks = left.par_chunks_mut(len).zip(right.par_chunks_mut(len));
        #[cfg(not(feature = "multicore"))]
        let chunks = left.chunks_mut(len).zip(right.chunks_mut(len));
        let [c0_acc, c2_acc] = chunks
            .enumerate()
            .map(|(chunk, (a, b))| self.fold_into(chunk, coefficients, witness, &fold, a, b))
            .the_best_reduce(
                || [S::Acc::default(), S::Acc::default()],
                |mut a, b| {
                    S::acc_merge(&mut a[0], b[0]);
                    S::acc_merge(&mut a[1], b[1]);
                    a
                },
            );
        let first_dense = [S::acc_finish(c0_acc), S::acc_finish(c2_acc)];
        let total_dense_rounds = self.log - low_rounds;
        let (tail, coordinates, values) = if left.is_empty() {
            prove_dot_with(left, right, claim, transcript, |round, coefficients| {
                message(low_rounds + round, coefficients)
            })?
        } else {
            prove_dot_packed(
                left,
                right,
                first_dense,
                total_dense_rounds,
                claim,
                transcript,
                |round, coefficients| message(low_rounds + round, coefficients),
            )?
        };
        rounds.extend(tail);
        point.extend(coordinates);
        Ok((rounds, point, values))
    }
}

/// Parallel `fold_dot_round_into` using `S::Acc` to avoid per-product reduction.
fn fold_dot_round_into_acc<S: PackedField>(
    left: &[S],
    right: &[S],
    folded: &mut [Vec<S>; 2],
    at: S,
) -> [S; 2] {
    const CHUNK: usize = 2048;
    let next = left.len().div_ceil(2);
    let [folded_left, folded_right] = folded;
    for table in [&mut *folded_left, &mut *folded_right] {
        table.truncate(next);
        table.resize(next, S::SC_ZERO);
    }
    let round = |(chunk, (a, b)): (usize, (&mut [S], &mut [S]))| {
        let start = 2 * chunk * CHUNK;
        let end = (start + 2 * a.len()).min(left.len());
        let l_src = &left[start..end];
        let r_src = &right[start..end];
        let mut c = S::Acc::default();
        let mut q = S::Acc::default();
        let n = a.len();
        let pairs = n / 2;
        for i in 0..pairs {
            let j = 4 * i;
            let a0 = l_src[j] + at * (l_src[j + 1] - l_src[j]);
            let b0 = r_src[j] + at * (r_src[j + 1] - r_src[j]);
            let a1 = l_src[j + 2]
                + at * (l_src.get(j + 3).copied().unwrap_or(S::SC_ZERO) - l_src[j + 2]);
            let b1 = r_src[j + 2]
                + at * (r_src.get(j + 3).copied().unwrap_or(S::SC_ZERO) - r_src[j + 2]);
            a[2 * i] = a0;
            a[2 * i + 1] = a1;
            b[2 * i] = b0;
            b[2 * i + 1] = b1;
            S::acc_add_mul(&mut c, a0, b0);
            S::acc_add_mul(&mut q, a1 - a0, b1 - b0);
        }
        if n & 1 != 0 {
            let i = n - 1;
            let j = 2 * i;
            let a0 = l_src[j] + at * (l_src.get(j + 1).copied().unwrap_or(S::SC_ZERO) - l_src[j]);
            let b0 = r_src[j] + at * (r_src.get(j + 1).copied().unwrap_or(S::SC_ZERO) - r_src[j]);
            a[i] = a0;
            b[i] = b0;
            S::acc_add_mul(&mut c, a0, b0);
            S::acc_add_mul(&mut q, S::SC_ZERO - a0, S::SC_ZERO - b0);
        }
        [c, q]
    };
    #[cfg(feature = "multicore")]
    let chunks = folded_left
        .par_chunks_mut(CHUNK)
        .zip(folded_right.par_chunks_mut(CHUNK));
    #[cfg(not(feature = "multicore"))]
    let chunks = folded_left
        .chunks_mut(CHUNK)
        .zip(folded_right.chunks_mut(CHUNK));
    let [c, q] = chunks.enumerate().map(round).the_best_reduce(
        || [S::Acc::default(), S::Acc::default()],
        |mut a, b| {
            S::acc_merge(&mut a[0], b[0]);
            S::acc_merge(&mut a[1], b[1]);
            a
        },
    );
    [S::acc_finish(c), S::acc_finish(q)]
}

fn prove_dot_packed<S: PackedField>(
    mut left: Vec<S>,
    mut right: Vec<S>,
    first_coefficients: [S; 2],
    total_rounds: usize,
    mut claim: S,
    transcript: &mut Blake2sTranscript,
    mut message: impl FnMut(usize, [S; 2]) -> [S; 2],
) -> Result<Sumcheck<S>, &'static str> {
    const SHORT_ROUND: usize = 1 << 14;
    let mut rounds = Vec::with_capacity(total_rounds);
    let mut point = Vec::with_capacity(total_rounds);
    let serial = crate::multicore::current_num_threads() == 1;
    let mut folded = [Vec::new(), Vec::new()];
    let mut coefficients = first_coefficients;
    while left.len() > 1 && rounds.len() < total_rounds {
        let (round, at) = prove_round(message(rounds.len(), coefficients), transcript);
        claim = eval_round(claim, coefficients, at);
        if serial || left.len() <= SHORT_ROUND {
            coefficients = fold_dot_round(&mut left, &mut right, at);
        } else {
            coefficients = fold_dot_round_into_acc(&left, &right, &mut folded, at);
            core::mem::swap(&mut left, &mut folded[0]);
            core::mem::swap(&mut right, &mut folded[1]);
        }
        rounds.push(round);
        point.push(at);
    }
    let mut l0 = left.first().copied().unwrap_or(S::SC_ZERO);
    let mut r0 = right.first().copied().unwrap_or(S::SC_ZERO);
    // Any remaining rounds fold a single nonzero entry against implicit zero upper halves.
    while rounds.len() < total_rounds {
        let prod = l0 * r0;
        let coeffs = [prod, prod];
        let (round, at) = prove_round(message(rounds.len(), coeffs), transcript);
        claim = eval_round(claim, coeffs, at);
        let one_minus_at = S::SC_ONE - at;
        l0 = l0 * one_minus_at;
        r0 = r0 * one_minus_at;
        rounds.push(round);
        point.push(at);
    }
    let terminal = [l0, r0];
    if claim != terminal[0] * terminal[1] {
        return Err("batched constraints fail");
    }
    Ok((rounds, point, terminal))
}

/// With the low coordinates fixed, a packed group is evaluated
/// directly from its bits and each word interval from its geometric weights.
struct ChunkFold<S> {
    width: usize,
    eq: [S; 1 << MAX_PACKED_ROUNDS],
    interval_stride: usize,
    interval: Vec<S>,
    shifted_prefix: Vec<[S; 64]>,
    patterns: Vec<Vec<S>>,
}

impl<S: PackedField> ChunkFold<S> {
    fn new(point: &[S]) -> Self {
        assert!((1..=MAX_PACKED_ROUNDS).contains(&point.len()));
        let eq_vec = eq_table(point);
        let width = eq_vec.len();
        let mut eq = [S::SC_ZERO; 1 << MAX_PACKED_ROUNDS];
        eq[..width].copy_from_slice(&eq_vec);
        let interval_stride = width + 1;
        let mut interval = vec![S::SC_ZERO; width * interval_stride];
        for start in 0..width {
            let base = start * interval_stride;
            for (i, &weight) in eq_vec[start..].iter().enumerate() {
                interval[base + i + 1] = interval[base + i] + scale(weight, 1 << i);
            }
        }
        let mut shifted_prefix = vec![[S::SC_ZERO; 64]; width + 1];
        for (weights, &prefix) in shifted_prefix.iter_mut().zip(&interval[..interval_stride]) {
            let mut value = prefix;
            for weight in weights {
                *weight = value;
                value = value + value;
            }
        }
        let patterns = eq_vec
            .chunks(8)
            .map(|byte| {
                let mut patterns = vec![S::SC_ZERO; 1 << byte.len()];
                for (i, &weight) in byte.iter().enumerate() {
                    for mask in 0..1 << i {
                        patterns[mask | (1 << i)] = patterns[mask] + weight;
                    }
                }
                patterns
            })
            .collect();
        Self {
            width,
            eq,
            interval_stride,
            interval,
            shifted_prefix,
            patterns,
        }
    }

    /// Within an aligned pair the folded weights are `a` and `2^width * a`.
    /// Both round coefficients are then linear in the witness bits. Tabulate
    /// their contributions for each byte of a word of aligned pairs.
    fn aligned_round_tables(&self) -> Vec<[[S; 2]; 256]> {
        let width = self.width;
        let pair_width = 2 * width;
        let step = S::from_word((1u64 << width) - 1);
        let mut tables = vec![[[S::SC_ZERO; 2]; 256]; 8];
        for (byte, table) in tables.iter_mut().enumerate() {
            for bit in 0..8 {
                let index = byte * 8 + bit;
                let offset = index % pair_width;
                let start = index - offset;
                let geometric = self.shifted_prefix[width][start];
                let value = geometric * self.value(1u64 << (index % width));
                let delta = value * step;
                let [constant, quadratic] = if offset < width {
                    [value, S::SC_ZERO - delta]
                } else {
                    [S::SC_ZERO, delta]
                };
                for pattern in 0..1 << bit {
                    let [a, b] = table[pattern];
                    table[pattern | (1 << bit)] = [a + constant, b + quadratic];
                }
            }
        }
        tables
    }

    #[inline(always)]
    fn pair_round_bits(&self, word: WordShape, start: usize, bits: u64) -> [S; 2] {
        let width = self.width;
        if bits == 0 {
            return [S::SC_ZERO; 2];
        }
        let a = self.group_weight(word, start);
        let b = self.group_weight(word, start + width);
        let left_bits = bits & (u64::MAX >> (64 - width));
        let right_bits = bits >> width;
        let left = if left_bits == 0 {
            S::SC_ZERO
        } else if width <= 8 {
            self.patterns[0][left_bits as usize]
        } else {
            self.value(left_bits)
        };
        let right = if right_bits == 0 {
            S::SC_ZERO
        } else if right_bits == left_bits {
            left
        } else if width <= 8 {
            self.patterns[0][right_bits as usize]
        } else {
            self.value(right_bits)
        };
        if S::SKIP_ZERO && a == S::SC_ZERO {
            if left_bits == right_bits {
                [S::SC_ZERO; 2]
            } else {
                [S::SC_ZERO, b * (right - left)]
            }
        } else if S::SKIP_ZERO && b == S::SC_ZERO {
            let c = if left_bits == 0 { S::SC_ZERO } else { a * left };
            if left_bits == right_bits {
                [c, S::SC_ZERO]
            } else if right_bits == 0 {
                [c, c]
            } else {
                [c, a * (left - right)]
            }
        } else {
            let c = if left_bits == 0 { S::SC_ZERO } else { a * left };
            let q = if left_bits == right_bits {
                S::SC_ZERO
            } else {
                (b - a) * (right - left)
            };
            [c, q]
        }
    }

    #[inline(always)]
    fn value(&self, bits: u64) -> S {
        match self.patterns.len() {
            1 => self.patterns[0][bits as usize],
            2 => {
                self.patterns[0][(bits & 0xff) as usize]
                    + self.patterns[1][((bits >> 8) & 0xff) as usize]
            }
            4 => {
                let b = bits.to_le_bytes();
                (self.patterns[0][usize::from(b[0])] + self.patterns[1][usize::from(b[1])])
                    + (self.patterns[2][usize::from(b[2])] + self.patterns[3][usize::from(b[3])])
            }
            _ => {
                let bytes = bits.to_le_bytes();
                let mut value = self.patterns[0][usize::from(bytes[0])];
                for (byte, table) in bytes[1..].iter().zip(&self.patterns[1..]) {
                    value = value + table[usize::from(*byte)];
                }
                value
            }
        }
    }

    #[inline(always)]
    fn group_weight(&self, word: WordShape, start: usize) -> S {
        let lo = start.max(word.bit);
        let hi = (start + self.width).min(word.bit + usize::from(word.width));
        if lo >= hi {
            S::SC_ZERO
        } else if start <= word.bit {
            self.interval[(lo - start) * self.interval_stride + (hi - lo)]
        } else {
            self.shifted_prefix[hi - lo][lo - word.bit]
        }
    }
}

/// Responses for a partial pair of folded groups. For a fixed overlap,
/// a pattern contributes linearly to the constant and quadratic coefficients.
struct BoundaryResponses<S> {
    width: usize,
    entries: Vec<[S; 2]>,
}

impl<S: PackedField> BoundaryResponses<S> {
    fn new(fold: &ChunkFold<S>) -> Option<Self> {
        let width = fold.width;
        // At width = 8 the table would allocate 1.1 MiB single-threaded and
        // miss L1; `pair_round` uses the 4 KiB L1-resident pattern table directly.
        if width > 4 {
            return None;
        }
        let patterns = 1 << width;
        let pair = 2 * width;
        let mut entries = vec![[S::SC_ZERO; 2]; pair * (pair + 1) / 2 * patterns];
        for hi in 1..=pair {
            for lo in 0..hi {
                let word = WordShape {
                    bit: lo,
                    width: (hi - lo) as u8,
                };
                let left = fold.group_weight(word, 0);
                let delta = fold.group_weight(word, width) - left;
                let offset = (hi * (hi - 1) / 2 + lo) * patterns;
                let table = &mut entries[offset..][..patterns];
                for bit in 0..width {
                    let weight = fold.value(1u64 << bit);
                    let a = left * weight;
                    let b = delta * weight;
                    for pattern in 0..1 << bit {
                        let [c, d] = table[pattern];
                        table[pattern | (1 << bit)] = [c + a, d + b];
                    }
                }
            }
        }
        Some(Self { width, entries })
    }

    #[inline(always)]
    fn round_bits(&self, word: WordShape, start: usize, bits: usize) -> [S; 2] {
        if bits == 0 {
            return [S::SC_ZERO; 2];
        }
        let pair = 2 * self.width;
        let lo = word.bit.saturating_sub(start);
        let hi = (word.bit + usize::from(word.width) - start).min(pair);
        let patterns = 1 << self.width;
        let offset = (hi * (hi - 1) / 2 + lo) * patterns;
        let [constant, left] = self.entries[offset + (bits & (patterns - 1))];
        let [_, right] = self.entries[offset + (bits >> self.width)];
        let quadratic = right - left;
        if start > word.bit {
            let shift = (start - word.bit) as u32;
            [constant.scale_pow2(shift), quadratic.scale_pow2(shift)]
        } else {
            [constant, quadratic]
        }
    }
}

#[inline(always)]
fn read_swapped(witness: &Packed, at: WordShape) -> u64 {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    let swap = |w: u64| ((w & EVEN) << 1) | ((w & !EVEN) >> 1);
    let index = at.bit / 64;
    let shift = at.bit % 64;
    let lo = swap(witness.words[index]) >> shift;
    let hi = if shift + usize::from(at.width) > 64 {
        swap(witness.words[index + 1]) << (64 - shift)
    } else {
        0
    };
    (lo | hi) & (u64::MAX >> (64 - usize::from(at.width)))
}

pub(super) trait PackedField: SumcheckField {
    const DENSE_LOG: usize;
    const SKIP_ZERO: bool;
    type Acc: Copy + Default + Send;
    fn from_word(value: u64) -> Self;
    fn scale_integer(self, factor: i128) -> Self;
    fn scale_pow2(self, shift: u32) -> Self;
    fn acc_add(acc: &mut Self::Acc, value: Self);
    fn acc_add_scaled_u64(acc: &mut Self::Acc, value: Self, factor: u64);
    fn acc_add_mul(acc: &mut Self::Acc, lhs: Self, rhs: Self);
    fn acc_merge(acc: &mut Self::Acc, other: Self::Acc);
    fn acc_finish(acc: Self::Acc) -> Self;
}

#[cfg(test)]
impl PackedField for Fp {
    const DENSE_LOG: usize = 17;
    const SKIP_ZERO: bool = false;
    type Acc = Self;

    fn from_word(value: u64) -> Self {
        Self::from(value)
    }

    fn scale_integer(self, factor: i128) -> Self {
        let magnitude = Self::from_u128(factor.unsigned_abs());
        self * if factor < 0 { -magnitude } else { magnitude }
    }

    fn scale_pow2(self, shift: u32) -> Self {
        self * Self::from_u128(1u128 << shift)
    }

    fn acc_add(acc: &mut Self::Acc, value: Self) {
        *acc += value;
    }

    fn acc_add_scaled_u64(acc: &mut Self::Acc, value: Self, factor: u64) {
        *acc += value * Self::from(factor);
    }

    fn acc_add_mul(acc: &mut Self::Acc, lhs: Self, rhs: Self) {
        *acc += lhs * rhs;
    }

    fn acc_merge(acc: &mut Self::Acc, other: Self::Acc) {
        *acc += other;
    }

    fn acc_finish(acc: Self::Acc) -> Self {
        acc
    }
}

impl PackedField for Fq2 {
    // Keep dense tables around 2^18 active entries (4 low rounds at 2.2M bits).
    const DENSE_LOG: usize = 18;
    const SKIP_ZERO: bool = true;
    type Acc = Fq2Acc;

    fn from_word(value: u64) -> Self {
        Self::from_coordinates([u128::from(value), 0])
    }

    fn scale_integer(self, factor: i128) -> Self {
        let value = self.scale(factor.unsigned_abs());
        if factor < 0 {
            Self::ZERO - value
        } else {
            value
        }
    }

    #[inline(always)]
    fn scale_pow2(self, shift: u32) -> Self {
        Fq2::scale_pow2(self, shift)
    }

    #[inline(always)]
    fn acc_add(acc: &mut Self::Acc, value: Self) {
        acc.add_fq2(value);
    }

    #[inline(always)]
    fn acc_add_scaled_u64(acc: &mut Self::Acc, value: Self, factor: u64) {
        acc.add_scaled_u64(value, factor);
    }

    #[inline(always)]
    fn acc_add_mul(acc: &mut Self::Acc, lhs: Self, rhs: Self) {
        acc.add_mul(lhs, rhs);
    }

    #[inline(always)]
    fn acc_merge(acc: &mut Self::Acc, other: Self::Acc) {
        acc.merge(other);
    }

    #[inline(always)]
    fn acc_finish(acc: Self::Acc) -> Self {
        acc.finish()
    }
}

fn scale<S: PackedField>(value: S, factor: i128) -> S {
    value.scale_integer(factor)
}

#[cfg(test)]
mod tests {
    use super::super::sumcheck::{dot_round, fold};
    use super::*;

    #[cfg(feature = "std")]
    #[test]
    fn discarding_the_chunk_index_keeps_slot_order() {
        let slots = [(CHUNK_BITS, 1), (CHUNK_BITS - 1, 2), (0, 1)];
        let words = slots.map(|(bit, width)| Interval::new(WordShape { bit, width }).unwrap());
        let mut chunks = BitChunks::from_intervals(words.into(), CHUNK_BITS + 1, CHUNK_LOG + 1);
        assert_eq!(chunks.order.len(), slots.len());
        assert_eq!(chunks.offsets.len(), 2);

        chunks.discard_chunk_index();

        assert_eq!(chunks.order.capacity(), 0);
        assert_eq!(chunks.offsets.capacity(), 0);
        assert!(
            chunks
                .intervals()
                .map(|word| (word.bit, word.width))
                .eq(slots)
        );
    }

    /// The order is the one a stable sort by first bit gives, whether or
    /// not a first bit has a high half.
    #[test]
    fn words_are_ordered_by_first_bit_and_then_by_index() {
        let word = |bit: usize| Interval::new(WordShape { bit, width: 1 }).unwrap();
        let top = Interval::ADDRESS_MASK as usize;
        for limit in [1, 100, 1 << 13, (1 << 13) + 1, top + 1] {
            // Many more words than distinct first bits for a small limit.
            let words: Vec<_> = (0..5000usize)
                .map(|i| word(i.wrapping_mul(0x9e37_79b9).rotate_left(7) % limit))
                .chain([word(limit - 1), word(0), word(limit - 1)])
                .collect();
            let mut expected: Vec<u32> = (0..words.len() as u32).collect();
            expected.sort_by_key(|&i| words[i as usize].bit());
            assert_eq!(order_by_bit(&words), expected, "first bits below {limit}");
        }
        assert!(order_by_bit(&[]).is_empty());
    }

    #[test]
    fn packed_rounds_match_dense_rounds() {
        let seeds = [3u64, 17, 41, 71, 101];
        check_packed_rounds(seeds.map(Fp::from));
        check_packed_rounds(
            seeds.map(|seed| Fq2::from_coordinates([u128::from(seed), u128::from(seed + 11)])),
        );
    }

    fn check_packed_rounds<S: PackedField + core::fmt::Debug>(point: [S; MAX_PACKED_ROUNDS]) {
        let witness = Packed {
            words: vec![0xf051_8752_9c65_70fb, 0x82bb_e67a_a4dc_125e],
        };
        let mut words = Vec::new();
        let mut coefficients = Vec::new();
        let mut weights = vec![S::SC_ZERO; 128];

        // Check every start alignment and limb width, including overlapping
        // views and words that cross a packed u64 boundary.
        for bit in 0..64 {
            for width in 1..=64 {
                let coefficient = S::from_word((bit * 13 + width * 19) as u64);
                words.push(
                    Interval::new(WordShape {
                        bit,
                        width: width as u8,
                    })
                    .unwrap(),
                );
                coefficients.push(coefficient);
                let mut weight = coefficient;
                for entry in &mut weights[bit..bit + width] {
                    *entry = *entry + weight;
                    weight = weight + weight;
                }
            }
        }
        let chunks = BitChunks {
            words,
            order: Vec::new(),
            offsets: Vec::new(),
            log: 7,
        };
        let mut values: Vec<_> = (0..128)
            .map(|bit| S::from_word(u64::from(witness.bit(bit))))
            .collect();
        assert_eq!(
            chunks.first_round(&coefficients, &witness),
            dot_round(&weights, &values),
        );
        for (i, &at) in point.iter().enumerate() {
            weights = fold(weights, at);
            values = fold(values, at);
            let fold = ChunkFold::new(&point[..=i]);
            assert_eq!(
                chunks.packed_round(&coefficients, &witness, &fold),
                dot_round(&weights, &values),
            );
        }
    }
}
