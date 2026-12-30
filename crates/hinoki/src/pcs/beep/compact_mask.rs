//! Lane-aware witness masking for the compact BEEP profile.
//!
//! The public masking seed selects a pad index and nonzero multiplier for
//! each data word. The prover adds the scaled secret pad to the word. A matching
//! coefficient at the pad's anchor preserves the opening. The lane rule covers
//! the tested Boolean fold schedules.
//! Joint hiding for the full Fiat–Shamir transcript remains an open argument.
//!
//! Masking covers whole final-fold blocks. The final message sends one
//! combination of each block, and the row at the zero point opens the first
//! pad of every lane. A data word alone in its block would rest on a single
//! pad, so the words below the first data word in its block are masked too.

use super::{F, Seed, random_fields};
#[cfg(feature = "multicore")]
use crate::multicore::prelude::*;
use alloc::{vec, vec::Vec};

pub(super) const PAD_WORDS: usize = 3072;

// The pads fill whole final-fold blocks at the widest second fold. A pad's
// lane is then its index modulo the lane count, and each level's code
// dimension divides the occupied prefix.
const _: () =
    assert!(PAD_WORDS.is_multiple_of(1 << (super::FIRST_FOLD_LOG + super::MAX_SECOND_FOLD_LOG)));
const _: () = assert!(PAD_WORDS <= u16::MAX as usize);

/// The stream of pad indices and multipliers. Workers can generate its
/// first bytes ahead of the reads; single-threaded callers read from an
/// L1-sized refillable buffer so every read stays on the fast inline path.
struct Stream {
    ahead: Vec<u8>,
    // The bytes of `ahead` already read.
    read: usize,
    // The stream after `ahead`.
    rest: crate::suite::Reader,
}

impl Stream {
    const REFILL_BYTES: usize = 8192;

    /// Precomputes the bytes needed for masking without retries when workers
    /// are available and `parallel` is enabled.
    #[cfg_attr(not(feature = "multicore"), allow(unused_variables))]
    fn new(mut reader: crate::suite::Reader, expected: usize, parallel: bool) -> Self {
        let mut ahead = Vec::new();
        #[cfg(feature = "multicore")]
        if parallel && crate::multicore::current_num_threads() > 1 && !crate::lowmem::active() {
            ahead = vec![0; expected];
            reader.fill_on_workers(&mut ahead);
            return Self {
                ahead,
                read: 0,
                rest: reader,
            };
        }
        if expected > 0 {
            let len = expected.next_multiple_of(128).min(Self::REFILL_BYTES);
            ahead = vec![0; len];
            reader.fill(&mut ahead);
        }
        Self {
            ahead,
            read: 0,
            rest: reader,
        }
    }

    #[inline]
    fn read_exact(&mut self, bytes: &mut [u8]) -> Option<()> {
        if let Some(ahead) = self.ahead.get(self.read..self.read + bytes.len()) {
            bytes.copy_from_slice(ahead);
            self.read += bytes.len();
            return Some(());
        }
        self.read_past(bytes)
    }

    /// Refill the buffer from the underlying XOF stream.
    #[cold]
    fn read_past(&mut self, mut bytes: &mut [u8]) -> Option<()> {
        let avail = self.ahead.len() - self.read;
        if avail > 0 {
            bytes[..avail].copy_from_slice(&self.ahead[self.read..]);
            bytes = &mut bytes[avail..];
        }
        if self.ahead.len() != Self::REFILL_BYTES {
            self.ahead.resize(Self::REFILL_BYTES, 0);
        }
        while !bytes.is_empty() {
            self.rest.fill(&mut self.ahead);
            let take = bytes.len().min(Self::REFILL_BYTES);
            bytes[..take].copy_from_slice(&self.ahead[..take]);
            self.read = take;
            bytes = &mut bytes[take..];
        }
        Some(())
    }

    /// Fast path to read 24 bytes (an 8-byte index word + 16-byte field word)
    /// directly from the precomputed buffer without intermediate copies.
    #[inline(always)]
    fn read_u64_and_f128(&mut self) -> Option<(u64, F)> {
        if let Some(chunk) = self.ahead.get(self.read..self.read + 24) {
            self.read += 24;
            let idx = u64::from_le_bytes(chunk[..8].try_into().unwrap());
            let scale = F::from_bytes(chunk[8..24].try_into().unwrap());
            return Some((idx, scale));
        }
        let mut idx_bytes = [0u8; 8];
        self.read_exact(&mut idx_bytes)?;
        let mut scale_bytes = [0u8; 16];
        self.read_exact(&mut scale_bytes)?;
        Some((u64::from_le_bytes(idx_bytes), F::from_bytes(scale_bytes)))
    }
}

/// Exact unsigned 64-bit remainder by an invariant divisor `d >= 1` using
/// Granlund–Montgomery multiply-shift (PLDI 1994, Theorem 4.2).
#[derive(Clone, Copy)]
struct FastRem {
    d: u64,
    mult: u64,
    shift: u32,
}

impl FastRem {
    #[inline]
    fn new(d: usize) -> Self {
        let d = d as u64;
        debug_assert!(d >= 1);
        if d.is_power_of_two() {
            return Self {
                d,
                mult: 0,
                shift: 0,
            };
        }
        let l = u64::BITS - (d - 1).leading_zeros();
        let mult = ((((1u128 << l) - u128::from(d)) << 64) / u128::from(d) + 1) as u64;
        Self {
            d,
            mult,
            shift: l - 1,
        }
    }

    #[inline(always)]
    fn rem(self, x: u64) -> usize {
        if self.mult == 0 {
            return (x & (self.d - 1)) as usize;
        }
        let t = ((u128::from(x) * u128::from(self.mult)) >> 64) as u64;
        let q = (t + ((x - t) >> 1)) >> self.shift;
        (x - q * self.d) as usize
    }
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) active: usize,
    pub(super) words: usize,
    pub(super) final_lanes: usize,
}

impl Layout {
    /// The mask anchors and occupied final-fold blocks form the message prefix.
    pub(super) fn message_end(&self) -> usize {
        PAD_WORDS + self.active.next_multiple_of(self.final_lanes)
    }

    /// Select distinct pads within each lane and exclude pads in that lane.
    /// Masking covers full blocks immediately after the pad anchors.
    fn visit(
        &self,
        seed: &Seed,
        parallel: bool,
        mut visit_mask: impl FnMut(usize, usize, F),
    ) -> Option<()> {
        let end = self.message_end();
        if end > self.words {
            return None;
        }
        // This domain label is part of the proof protocol.
        let mut hash = crate::suite::domain("Halo2 BEEP compact mixer v1");
        hash.update(seed);
        // Read the same byte stream in large chunks so the XOF can fill multiple
        // blocks at once. Keep any unused bytes across lanes and scale retries.
        // Each word reads a pad index and a scale. A zero scale requires another read.
        let expected = (end - PAD_WORDS) * (size_of::<u64>() + size_of::<F>());
        let mut stream = Stream::new(crate::suite::expand(&hash), expected, parallel);
        let per_lane = (end - PAD_WORDS) / self.final_lanes;
        let base_pads: [u16; PAD_WORDS] = core::array::from_fn(|k| k as u16);
        // Precompute exact fast-modulo multipliers for every `remaining` count
        // that occurs across lanes. Lanes have at most two distinct eligible
        // counts (`PAD_WORDS - PAD_WORDS / final_lanes` or one fewer when
        // `PAD_WORDS` is not a multiple of `final_lanes`).
        let max_elig = PAD_WORDS - PAD_WORDS / self.final_lanes;
        let min_elig = PAD_WORDS - PAD_WORDS.div_ceil(self.final_lanes);
        if per_lane > min_elig {
            return None;
        }
        if per_lane == 0 {
            return Some(());
        }
        let rem_base = min_elig - per_lane + 1;
        let rems: Vec<FastRem> = (rem_base..=max_elig).map(FastRem::new).collect();
        let mut available = Vec::with_capacity(PAD_WORDS);
        for lane in 0..self.final_lanes {
            available.clear();
            // Keep the eligible pads in index order, skipping this lane.
            let mut start = 0usize;
            for skip in (lane..PAD_WORDS).step_by(self.final_lanes) {
                available.extend_from_slice(&base_pads[start..skip]);
                start = skip + 1;
            }
            available.extend_from_slice(&base_pads[start..PAD_WORDS]);
            let first = PAD_WORDS + lane;
            let elig = available.len();
            for (i, pos) in (first..end).step_by(self.final_lanes).enumerate() {
                let remaining = elig - i;
                let (raw_idx, mut scale) = stream.read_u64_and_f128()?;
                let j = i + rems[remaining - rem_base].rem(raw_idx);
                available.swap(i, j);
                while scale == F::ZERO {
                    let mut bytes = [0; size_of::<F>()];
                    stream.read_exact(&mut bytes)?;
                    scale = F::from_bytes(bytes);
                }
                visit_mask(pos, usize::from(available[i]), scale);
            }
        }
        Some(())
    }

    /// Parallel lane visitor when no zero-scale retry occurs (overwhelmingly
    /// common: $1 - O(n \cdot 2^{-128})$). Each worker expands its own L1-sized
    /// XOF window directly at the exact byte offset for its lanes, avoiding
    /// both serial lane execution and any 1.4+ MiB intermediate buffer.
    /// Returns `None` on invalid layout, `Some(Err(()))` if any zero scale is
    /// encountered (caller falls back to sequential `visit`), or `Some(Ok(results))`.
    #[cfg(feature = "multicore")]
    fn try_visit_lanes_parallel<T: Send>(
        &self,
        seed: &Seed,
        init: impl Fn() -> T + Sync,
        visit_lane: impl Fn(&mut T, usize, usize, F) + Sync,
        finish: impl Fn(&mut T) + Sync,
    ) -> Option<Result<Vec<T>, ()>> {
        let end = self.message_end();
        if end > self.words {
            return None;
        }
        let per_lane = (end - PAD_WORDS) / self.final_lanes;
        let max_elig = PAD_WORDS - PAD_WORDS / self.final_lanes;
        let min_elig = PAD_WORDS - PAD_WORDS.div_ceil(self.final_lanes);
        if per_lane > min_elig {
            return None;
        }
        if per_lane == 0 {
            return Some(Ok(Vec::new()));
        }
        let rem_base = min_elig - per_lane + 1;
        let rems: Vec<FastRem> = (rem_base..=max_elig).map(FastRem::new).collect();
        let base_pads: [u16; PAD_WORDS] = core::array::from_fn(|k| k as u16);
        let mut hash = crate::suite::domain("Halo2 BEEP compact mixer v1");
        hash.update(seed);
        let bytes_per_lane = per_lane * (size_of::<u64>() + size_of::<F>());
        let workers = crate::multicore::current_num_threads();
        // Align lane chunk size to a multiple of 4 when possible so each
        // worker's starting byte offset (`chunk_start * per_lane * 24`) is
        // a multiple of 32 bytes (BLAKE2Xs block size) for fast SIMD fills.
        let chunk_lanes = self
            .final_lanes
            .div_ceil(workers)
            .next_multiple_of(4)
            .min(self.final_lanes)
            .max(1);
        let num_chunks = self.final_lanes.div_ceil(chunk_lanes);
        let zero_seen = core::sync::atomic::AtomicBool::new(false);

        let parts: Vec<T> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let mut acc = init();
                let lane_start = chunk_idx * chunk_lanes;
                let lane_end = (lane_start + chunk_lanes).min(self.final_lanes);
                let mut reader = crate::suite::expand(&hash);
                reader.set_position((lane_start * bytes_per_lane) as u64);
                let total_bytes = (lane_end - lane_start) * bytes_per_lane;
                let mut stream = Stream::new(reader, total_bytes, false);
                let mut available = Vec::with_capacity(PAD_WORDS);
                for lane in lane_start..lane_end {
                    if zero_seen.load(core::sync::atomic::Ordering::Relaxed) {
                        return acc;
                    }
                    available.clear();
                    let mut start = 0usize;
                    for skip in (lane..PAD_WORDS).step_by(self.final_lanes) {
                        available.extend_from_slice(&base_pads[start..skip]);
                        start = skip + 1;
                    }
                    available.extend_from_slice(&base_pads[start..PAD_WORDS]);
                    let first = PAD_WORDS + lane;
                    let elig = available.len();
                    for (i, pos) in (first..end).step_by(self.final_lanes).enumerate() {
                        let remaining = elig - i;
                        let Some((raw_idx, scale)) = stream.read_u64_and_f128() else {
                            zero_seen.store(true, core::sync::atomic::Ordering::Relaxed);
                            return acc;
                        };
                        if scale == F::ZERO {
                            zero_seen.store(true, core::sync::atomic::Ordering::Relaxed);
                            return acc;
                        }
                        let j = i + rems[remaining - rem_base].rem(raw_idx);
                        available.swap(i, j);
                        visit_lane(&mut acc, pos, usize::from(available[i]), scale);
                    }
                }
                finish(&mut acc);
                acc
            })
            .collect();

        if zero_seen.load(core::sync::atomic::Ordering::Relaxed) {
            return Some(Err(()));
        }
        Some(Ok(parts))
    }

    #[cfg(feature = "multicore")]
    fn try_accumulate_pads_parallel(
        &self,
        weights: &[F],
        start: usize,
        seed: &Seed,
    ) -> Option<Result<Vec<F>, ()>> {
        const STRIP: usize = 64;
        struct Acc {
            pads: Vec<F>,
            pad_buf: [usize; STRIP],
            scale_buf: [F; STRIP],
            w_buf: [F; STRIP],
            prod_buf: [F; STRIP],
            n: usize,
        }
        let opt_f = crate::binary_field::opt_f_enabled();
        let flush = |acc: &mut Acc| {
            if acc.n > 0 {
                if opt_f {
                    crate::binary_field::mul_slices(
                        &acc.scale_buf[..acc.n],
                        &acc.w_buf[..acc.n],
                        &mut acc.prod_buf[..acc.n],
                    );
                    for k in 0..acc.n {
                        acc.pads[acc.pad_buf[k]] += acc.prod_buf[k];
                    }
                } else {
                    for k in 0..acc.n {
                        acc.pads[acc.pad_buf[k]] += acc.scale_buf[k] * acc.w_buf[k];
                    }
                }
                acc.n = 0;
            }
        };
        let parts = self.try_visit_lanes_parallel(
            seed,
            || Acc {
                pads: vec![F::ZERO; PAD_WORDS],
                pad_buf: [0; STRIP],
                scale_buf: [F::ZERO; STRIP],
                w_buf: [F::ZERO; STRIP],
                prod_buf: [F::ZERO; STRIP],
                n: 0,
            },
            |acc, pos, pad, scale| {
                if let Some(i) = pos.checked_sub(start) {
                    acc.pad_buf[acc.n] = pad;
                    acc.scale_buf[acc.n] = scale;
                    acc.w_buf[acc.n] = weights[i];
                    acc.n += 1;
                    if acc.n == STRIP {
                        flush(acc);
                    }
                }
            },
            flush,
        )?;
        match parts {
            Err(()) => Some(Err(())),
            Ok(parts) => {
                let mut total = vec![F::ZERO; PAD_WORDS];
                for part in parts {
                    for (dst, val) in total.iter_mut().zip(part.pads) {
                        *dst += val;
                    }
                }
                Some(Ok(total))
            }
        }
    }

    pub(super) fn mask(&self, words: &[F], seed: &Seed) -> Option<Vec<F>> {
        let (data, unused) = words.split_at_checked(self.active)?;
        if unused.iter().any(|&word| word != F::ZERO) {
            return None;
        }
        let mut message = random_fields(PAD_WORDS)?;
        message.resize(self.words, F::ZERO);
        let end = self.message_end();
        let start = end - self.active;
        #[cfg(feature = "multicore")]
        if crate::multicore::current_num_threads() > 1
            && !crate::lowmem::active()
            && end - PAD_WORDS >= 1024
        {
            const STRIP: usize = 64;
            struct MaskAcc {
                entries: Vec<(usize, F)>,
                pos_buf: [usize; STRIP],
                scale_buf: [F; STRIP],
                pad_val_buf: [F; STRIP],
                prod_buf: [F; STRIP],
                n: usize,
            }
            let pads_ro = &message[..PAD_WORDS];
            let opt_f = crate::binary_field::opt_f_enabled();
            let flush = |acc: &mut MaskAcc| {
                if acc.n > 0 {
                    if opt_f {
                        crate::binary_field::mul_slices(
                            &acc.scale_buf[..acc.n],
                            &acc.pad_val_buf[..acc.n],
                            &mut acc.prod_buf[..acc.n],
                        );
                        for k in 0..acc.n {
                            let p = acc.pos_buf[k];
                            let word = p.checked_sub(start).map_or(F::ZERO, |i| data[i]);
                            acc.entries.push((p, word + acc.prod_buf[k]));
                        }
                    } else {
                        for k in 0..acc.n {
                            let p = acc.pos_buf[k];
                            let word = p.checked_sub(start).map_or(F::ZERO, |i| data[i]);
                            acc.entries
                                .push((p, word + acc.scale_buf[k] * acc.pad_val_buf[k]));
                        }
                    }
                    acc.n = 0;
                }
            };
            let per_chunk_cap = (end - PAD_WORDS)
                .div_ceil(crate::multicore::current_num_threads())
                .saturating_add(self.final_lanes);
            if let Ok(parts) = self.try_visit_lanes_parallel(
                seed,
                || MaskAcc {
                    entries: Vec::with_capacity(per_chunk_cap),
                    pos_buf: [0; STRIP],
                    scale_buf: [F::ZERO; STRIP],
                    pad_val_buf: [F::ZERO; STRIP],
                    prod_buf: [F::ZERO; STRIP],
                    n: 0,
                },
                |acc, pos, pad, scale| {
                    acc.pos_buf[acc.n] = pos;
                    acc.scale_buf[acc.n] = scale;
                    acc.pad_val_buf[acc.n] = pads_ro[pad];
                    acc.n += 1;
                    if acc.n == STRIP {
                        flush(acc);
                    }
                },
                flush,
            )? {
                for part in parts {
                    for (pos, val) in part.entries {
                        message[pos] = val;
                    }
                }
                return Some(message);
            }
        }
        if crate::binary_field::opt_f_enabled() {
            const STRIP: usize = 64;
            let mut pos_buf = [0usize; STRIP];
            let mut scale_buf = [F::ZERO; STRIP];
            let mut pad_val_buf = [F::ZERO; STRIP];
            let mut prod_buf = [F::ZERO; STRIP];
            let mut n = 0usize;
            self.visit(seed, true, |pos, pad, scale| {
                pos_buf[n] = pos;
                scale_buf[n] = scale;
                pad_val_buf[n] = message[pad];
                n += 1;
                if n == STRIP {
                    crate::binary_field::mul_slices(&scale_buf, &pad_val_buf, &mut prod_buf);
                    for k in 0..STRIP {
                        let p = pos_buf[k];
                        let word = p.checked_sub(start).map_or(F::ZERO, |i| data[i]);
                        message[p] = word + prod_buf[k];
                    }
                    n = 0;
                }
            })?;
            if n > 0 {
                crate::binary_field::mul_slices(
                    &scale_buf[..n],
                    &pad_val_buf[..n],
                    &mut prod_buf[..n],
                );
                for k in 0..n {
                    let p = pos_buf[k];
                    let word = p.checked_sub(start).map_or(F::ZERO, |i| data[i]);
                    message[p] = word + prod_buf[k];
                }
            }
            return Some(message);
        }
        self.visit(seed, true, |pos, pad, scale| {
            // Words below `start` complete a block and hold no data.
            let word = pos.checked_sub(start).map_or(F::ZERO, |i| data[i]);
            message[pos] = word + scale * message[pad];
        })?;
        Some(message)
    }

    pub(super) fn extend_weights(
        &self,
        weights: &[F],
        seed: &Seed,
        parallel: bool,
    ) -> Option<Vec<F>> {
        let (weights, unused) = weights.split_at_checked(self.active)?;
        if unused.iter().any(|&weight| weight != F::ZERO) {
            return None;
        }
        let end = self.message_end();
        let start = end - self.active;
        let mut result = vec![F::ZERO; self.words];
        result.get_mut(start..end)?.copy_from_slice(weights);
        #[cfg(feature = "multicore")]
        if parallel
            && crate::multicore::current_num_threads() > 1
            && !crate::lowmem::active()
            && end - PAD_WORDS >= 1024
            && let Ok(pads) = self.try_accumulate_pads_parallel(weights, start, seed)?
        {
            result[..PAD_WORDS].copy_from_slice(&pads);
            return Some(result);
        }
        if crate::binary_field::opt_f_enabled() {
            const STRIP: usize = 64;
            let mut pad_buf = [0usize; STRIP];
            let mut scale_buf = [F::ZERO; STRIP];
            let mut w_buf = [F::ZERO; STRIP];
            let mut prod_buf = [F::ZERO; STRIP];
            let mut n = 0usize;
            self.visit(seed, parallel, |pos, pad, scale| {
                if let Some(i) = pos.checked_sub(start) {
                    pad_buf[n] = pad;
                    scale_buf[n] = scale;
                    w_buf[n] = weights[i];
                    n += 1;
                    if n == STRIP {
                        crate::binary_field::mul_slices(&scale_buf, &w_buf, &mut prod_buf);
                        for k in 0..STRIP {
                            result[pad_buf[k]] += prod_buf[k];
                        }
                        n = 0;
                    }
                }
            })?;
            if n > 0 {
                crate::binary_field::mul_slices(&scale_buf[..n], &w_buf[..n], &mut prod_buf[..n]);
                for k in 0..n {
                    result[pad_buf[k]] += prod_buf[k];
                }
            }
            return Some(result);
        }
        self.visit(seed, parallel, |pos, pad, scale| {
            if let Some(i) = pos.checked_sub(start) {
                result[pad] += scale * weights[i];
            }
        })?;
        Some(result)
    }

    /// Compute `scale * fold_low(extend_weights(weights, seed), folds)` directly
    /// without materializing the full `self.words`-element extended vector or
    /// running `folds.len()` rounds of dense `bind_low`.
    pub(super) fn fold_extended_weights(
        &self,
        weights: &[F],
        seed: &Seed,
        folds: &[F],
        scale: F,
    ) -> Option<Vec<F>> {
        let (weights, unused) = weights.split_at_checked(self.active)?;
        if unused.iter().any(|&weight| weight != F::ZERO) {
            return None;
        }
        let end = self.message_end();
        if end > self.words {
            return None;
        }
        let start = end - self.active;
        let d = folds.len();
        let out_len = self.words >> d;
        let mut out = vec![F::ZERO; out_len];
        if scale == F::ZERO {
            let per_lane = (end - PAD_WORDS) / self.final_lanes;
            let min_eligible = PAD_WORDS - PAD_WORDS.div_ceil(self.final_lanes);
            if per_lane > min_eligible {
                return None;
            }
            return Some(out);
        }
        let mut eq_folds = crate::binary_field::equality_table(folds);
        if scale != F::ONE {
            crate::binary_field::mul_scalar_in_place(&mut eq_folds, scale);
        }
        let stride = eq_folds.len();

        // Direct contribution from weights placed at [start..end).
        let mut pos = start;
        while pos < end {
            let bucket = pos >> d;
            let offset = pos & (stride - 1);
            let take = (stride - offset).min(end - pos);
            let w_slice = &weights[pos - start..pos - start + take];
            let eq_slice = &eq_folds[offset..offset + take];
            out[bucket] += crate::binary_field::dot(w_slice, eq_slice);
            pos += take;
        }

        // Pad contribution accumulated into the 3,072-entry L1-hot pad table,
        // then folded into `out` via `eq_folds`.
        #[cfg(feature = "multicore")]
        let pads = if crate::multicore::current_num_threads() > 1
            && !crate::lowmem::active()
            && end - PAD_WORDS >= 1024
        {
            self.try_accumulate_pads_parallel(weights, start, seed)?
                .ok()
        } else {
            None
        };
        #[cfg(not(feature = "multicore"))]
        let pads: Option<Vec<F>> = None;
        let pads = match pads {
            Some(p) => p,
            None => {
                let mut pads = vec![F::ZERO; PAD_WORDS];
                if crate::binary_field::opt_f_enabled() {
                    const STRIP: usize = 64;
                    let mut pad_buf = [0usize; STRIP];
                    let mut scale_buf = [F::ZERO; STRIP];
                    let mut w_buf = [F::ZERO; STRIP];
                    let mut prod_buf = [F::ZERO; STRIP];
                    let mut n = 0usize;
                    self.visit(seed, false, |pos, pad, s| {
                        if let Some(i) = pos.checked_sub(start) {
                            pad_buf[n] = pad;
                            scale_buf[n] = s;
                            w_buf[n] = weights[i];
                            n += 1;
                            if n == STRIP {
                                crate::binary_field::mul_slices(&scale_buf, &w_buf, &mut prod_buf);
                                for k in 0..STRIP {
                                    pads[pad_buf[k]] += prod_buf[k];
                                }
                                n = 0;
                            }
                        }
                    })?;
                    if n > 0 {
                        crate::binary_field::mul_slices(
                            &scale_buf[..n],
                            &w_buf[..n],
                            &mut prod_buf[..n],
                        );
                        for k in 0..n {
                            pads[pad_buf[k]] += prod_buf[k];
                        }
                    }
                } else {
                    const BATCH: usize = 4;
                    let mut pad_buf = [0usize; BATCH];
                    let mut scale_buf = [F::ZERO; BATCH];
                    let mut w_buf = [F::ZERO; BATCH];
                    let mut n = 0usize;
                    self.visit(seed, false, |pos, pad, s| {
                        if let Some(i) = pos.checked_sub(start) {
                            pad_buf[n] = pad;
                            scale_buf[n] = s;
                            w_buf[n] = weights[i];
                            n += 1;
                            if n == BATCH {
                                let prod =
                                    crate::binary_field::independent_products(scale_buf, w_buf);
                                for k in 0..BATCH {
                                    pads[pad_buf[k]] += prod[k];
                                }
                                n = 0;
                            }
                        }
                    })?;
                    for k in 0..n {
                        pads[pad_buf[k]] += scale_buf[k] * w_buf[k];
                    }
                }
                pads
            }
        };

        let mut p = 0;
        while p < PAD_WORDS {
            let bucket = p >> d;
            let offset = p & (stride - 1);
            let take = (stride - offset).min(PAD_WORDS - p);
            out[bucket] +=
                crate::binary_field::dot(&pads[p..p + take], &eq_folds[offset..offset + take]);
            p += take;
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_field::dot;

    #[test]
    fn fast_rem_matches_u64_modulo_across_edge_cases() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for d in [
            1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 255, 256, 257, 1023, 1024, 1025, 2824, 3060,
            3071, 3072,
        ] {
            let fr = FastRem::new(d);
            for v in [
                0u64,
                1,
                d as u64 - 1,
                d as u64,
                d as u64 + 1,
                (1u64 << 32) - 1,
                1u64 << 32,
                u64::MAX - 2,
                u64::MAX - 1,
                u64::MAX,
            ] {
                assert_eq!(fr.rem(v), (v % d as u64) as usize, "d={d}, v={v}");
            }
            for _ in 0..64 {
                let v = next();
                assert_eq!(fr.rem(v), (v % d as u64) as usize, "d={d}, v={v}");
            }
        }
    }

    #[test]
    fn buffered_masking_matches_the_unbuffered_stream() {
        let layout = Layout {
            active: 4737,
            words: 8192,
            final_lanes: 128,
        };
        let seed = [7; 32];
        let mut visits = Vec::new();
        layout
            .visit(&seed, true, |pos, pad, scale| {
                visits.push((pos, pad, scale))
            })
            .unwrap();

        // Replay the original small reads independently of the buffered
        // visitor. Each lane ends partway through a buffer for this layout.
        let mut hash = crate::suite::domain("Halo2 BEEP compact mixer v1");
        hash.update(&seed);
        let mut stream = crate::suite::expand(&hash);
        let mut visits = visits.into_iter();
        let first_block = PAD_WORDS / layout.final_lanes;
        let end_block = first_block + layout.active.div_ceil(layout.final_lanes);
        for lane in 0..layout.final_lanes {
            let mut pads: Vec<_> = (0..PAD_WORDS)
                .filter(|i| i % layout.final_lanes != lane)
                .collect();
            for (i, block) in (first_block..end_block).enumerate() {
                let pos = block * layout.final_lanes + lane;
                let mut index = [0; 8];
                stream.fill(&mut index);
                let offset = u64::from_le_bytes(index) % (pads.len() - i) as u64;
                pads.swap(i, i + offset as usize);
                let mut bytes = [0; 16];
                stream.fill(&mut bytes);
                let scale = F::from_bytes(bytes);
                assert_ne!(scale, F::ZERO, "the fixed seed requires no retries");
                assert_eq!(visits.next(), Some((pos, pads[i], scale)), "word {pos}");
            }
        }
        assert_eq!(visits.next(), None);
    }

    #[test]
    fn a_stream_made_ahead_reads_the_bytes_of_the_stream() {
        let seed = [9; 32];
        // A scale retry makes one read cross the end of the precomputed bytes.
        let reads = [8, 16, 8, 16, 16, 8, 16, 8, 16];
        let mut expected = crate::suite::masks(&seed);
        for parallel in [false, true] {
            for ahead in [0, 24, 60, 72, 1 << 15] {
                expected.set_position(0);
                let mut stream = Stream::new(crate::suite::masks(&seed), ahead, parallel);
                for _ in 0..(ahead / 24 + 2) {
                    for len in reads {
                        let mut bytes = [0; 16];
                        stream.read_exact(&mut bytes[..len]).unwrap();
                        let mut wanted = [0; 16];
                        expected.fill(&mut wanted[..len]);
                        assert_eq!(bytes, wanted, "{ahead} bytes made ahead (par={parallel})");
                    }
                }
            }
        }
    }

    #[test]
    fn reweights_the_opening_and_assigns_distinct_unrevealed_pads() {
        let layout = Layout {
            active: 4476,
            words: 8192,
            final_lanes: 256,
        };
        let seed = [42; 32];
        let mut seen = vec![vec![false; PAD_WORDS]; layout.final_lanes];
        layout
            .visit(&seed, true, |pos, pad, scale| {
                let lane = pos % layout.final_lanes;
                assert_ne!(pad % layout.final_lanes, lane);
                assert_ne!(scale, F::ZERO);
                assert!(!core::mem::replace(&mut seen[lane][pad], true));
            })
            .unwrap();
        let values: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(72 + 891 * i as u128))
            .collect();
        let weights: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(33 + 19 * i as u128))
            .collect();
        let message = layout.mask(&values, &seed).unwrap();
        let physical = layout.extend_weights(&weights, &seed, true).unwrap();
        assert_eq!(dot(&physical, &message), dot(&weights, &values));
    }

    #[test]
    fn mixes_every_word_of_the_first_occupied_block() {
        // The first data word is the last word of its block.
        let layout = Layout {
            active: 4737,
            words: 8192,
            final_lanes: 128,
        };
        let end = layout.message_end();
        let start = end - layout.active;
        assert_eq!(start, PAD_WORDS + layout.final_lanes - 1);

        let seed = [7; 32];
        let mut mixed = vec![false; layout.words];
        layout
            .visit(&seed, false, |pos, _, _| {
                assert!(!core::mem::replace(&mut mixed[pos], true));
            })
            .unwrap();
        for (pos, &mixed) in mixed.iter().enumerate() {
            assert_eq!(mixed, (PAD_WORDS..end).contains(&pos));
        }

        let values: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(5 + 77 * i as u128))
            .collect();
        let weights: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(9 + 31 * i as u128))
            .collect();
        let message = layout.mask(&values, &seed).unwrap();
        let physical = layout.extend_weights(&weights, &seed, false).unwrap();
        // The added words hold a scaled pad and carry no opening weight.
        layout
            .visit(&seed, false, |pos, pad, scale| {
                if pos < start {
                    assert_eq!(message[pos], scale * message[pad]);
                    assert_eq!(physical[pos], F::ZERO);
                }
            })
            .unwrap();
        assert!(message[end..].iter().all(|&word| word == F::ZERO));
        assert_eq!(dot(&physical, &message), dot(&weights, &values));
    }

    #[test]
    fn folded_extended_weights_match_dense_extend_and_fold() {
        let layout = Layout {
            active: 4737,
            words: 8192,
            final_lanes: 128,
        };
        let seed = [13; 32];
        let weights: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(11 + 53 * i as u128))
            .collect();
        let dense_initial = layout.extend_weights(&weights, &seed, false).unwrap();
        let all_folds: Vec<_> = (0..13)
            .map(|i| match i {
                0 => F::ZERO,
                1 => F::ONE,
                _ => F::from_bits((i as u128 + 3).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            })
            .collect();
        for d in [0, 1, 4, 7, 8, 12, 13] {
            let mut expected = dense_initial.clone();
            for &x in &all_folds[..d] {
                super::super::bind_low(&mut expected, x);
            }
            for scale in [F::ZERO, F::ONE, F::from_bits(0xdead_beef)] {
                let scaled_expected: Vec<_> = expected.iter().map(|&w| w * scale).collect();
                let actual = layout
                    .fold_extended_weights(&weights, &seed, &all_folds[..d], scale)
                    .unwrap();
                assert_eq!(actual, scaled_expected, "d={d}, scale={scale:?}");
            }
        }
    }
}
