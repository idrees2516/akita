//! RAM-capped streaming sumcheck pass, separated from trace emission.
//!
//! Every materialized Akita sumcheck kernel holds its evaluation tables in
//! memory for the whole protocol: the tables halve each round, but their
//! initial footprint is the full domain. This module provides the
//! complementary pass from the small-space sumcheck literature
//! (Cormode--Thaler--Yi; Bagad--Dao--Domb--Thaler, the recompute-per-round
//! square-root-space algorithm; Nair--Thaler--Zhu's small-space Jolt prover):
//! round messages are computed from **replayable row blocks** rather than
//! retained tables, and the kernel switches to the standard dense in-place
//! fold as soon as the dense tables fit the cap ("stop space-controlling
//! early").
//!
//! Two contracts make the pass streaming rather than merely small:
//!
//! * The kernel never owns the trace. Rows arrive through the
//!   [`RowSource`] trait, which separates *emission* (how rows are produced
//!   or stored) from *proving* (this kernel's block scans). A
//!   [`TableSource`] replays materialized rows; an [`EmissionSource`] calls a
//!   caller-owned [`RowEmitter`] closure that regenerates each row on demand,
//!   so a witness builder can emit rows directly into the sumcheck without
//!   materializing them; a [`CheckpointSource`] stores one row every
//!   `stride` rows and replays forward from the nearest checkpoint.
//! * Every buffer the kernel allocates is accounted against an explicit
//!   [`RamCap`] in field elements: the equality-prefix table, the block
//!   chunk buffer, the per-block fold accumulators, and the post-switch
//!   dense tables. [`StreamingPlan`] reports the footprint before any pass
//!   runs, and [`RamCap::min_for`] states the square-root floor below which
//!   no schedule exists.
//!
//! Geometry. The kernel proves a product sumcheck
//! `sum_{x in {0,1}^ell} prod_{k=0}^{width-1} p_k(x)` over a little-endian
//! row domain, binding variables LSB-first (round `i` binds coordinate `i`,
//! the convention of [`crate::runner::PointOrder::LsbFirst`]). In streaming
//! round `i` the rows sharing one remaining suffix `x''` (coordinates
//! `i+1..ell-1`) form one contiguous block of `2^(i+1)` rows; the kernel
//! folds each factor over the block's bound prefix with the equality table,
//! interpolates the current variable at the evaluation points `0..width`,
//! and accumulates the product into the round message — one pass per round.
//! After the switch round the materialized dense tables are folded in place
//! by `akita_algebra::poly::fold_evals_with_spare`, exactly like the
//! materialized kernels.
//!
//! The pass is driven by the canonical round loop through the standard
//! [`crate::SumcheckKernel`] interface, so it runs under `prove_sumcheck`
//! with byte-identical transcripts: only the kernel's memory behavior
//! differs from a materialized product kernel.

use akita_algebra::eq_poly::EqPolynomial;
use akita_algebra::poly::fold_evals_with_spare;
use akita_error::{checked, AkitaError};
use jolt_field::{Field, Fold};
use jolt_poly::UnivariatePoly;

/// An explicit RAM budget in field elements.
///
/// The cap bounds every buffer the streaming kernel allocates: the
/// equality-prefix table, the block chunk buffer, the fold accumulators, and
/// the post-switch dense tables. It is stated in elements, not bytes, so it
/// is field-size independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RamCap(pub usize);

impl RamCap {
    /// A cap of `elements` field elements.
    #[must_use]
    pub const fn from_elements(elements: usize) -> Self {
        Self(elements)
    }

    /// A cap of `mib` mebibytes for field elements of `elem_size` bytes.
    ///
    /// # Errors
    ///
    /// Returns an error when the byte-to-element conversion overflows.
    pub fn from_mib(mib: usize, elem_size: usize) -> Result<Self, AkitaError> {
        let bytes = checked::product([mib, 1 << 20])
            .ok_or_else(|| AkitaError::InvalidSetup("ram cap byte size overflow".into()))?;
        let elements = checked::exact_div(bytes, elem_size.max(1)).ok_or_else(|| {
            AkitaError::InvalidSetup("ram cap element size must divide the byte budget".into())
        })?;
        Ok(Self(elements))
    }

    /// The minimum cap with any feasible streaming schedule for `rows` rows
    /// of `width` factors: `min over s of max(2^s, width * rows >> s)`.
    #[must_use]
    pub fn min_for(rows: usize, width: usize) -> Self {
        let rounds = if rows.is_power_of_two() && rows >= 2 {
            rows.trailing_zeros() as usize
        } else {
            return Self(usize::MAX / 2);
        };
        (0..=rounds)
            .map(|round| {
                let dense = checked::product([width, rows >> round]).unwrap_or(usize::MAX);
                let eq = checked::pow2(round).unwrap_or(usize::MAX);
                dense.max(eq)
            })
            .min()
            .map(Self)
            .unwrap_or(Self(usize::MAX))
    }
}

/// A replayable source of sumcheck rows in little-endian index order.
///
/// Row `i` is `width` field elements: the value of each product factor at
/// the boolean point with little-endian index `i`.
///
/// `read_rows` must fill `out` (length `count * width`) with rows
/// `start..start + count` in row-major order. Reads are unrestricted in
/// position and may repeat: streaming rounds re-read blocks every round, so
/// sources regenerate rows on demand instead of storing them.
pub trait RowSource<E: Field>: Send + Sync {
    /// Number of rows; must be a power of two at least two.
    fn rows(&self) -> usize;

    /// Product factors per row; the sumcheck degree bound.
    fn width(&self) -> usize;

    /// Fill `out` with rows `start..start + count`.
    ///
    /// # Errors
    ///
    /// Returns an error when the requested range or the output length is
    /// invalid, or when row generation fails.
    fn read_rows(&self, start: usize, count: usize, out: &mut [E]) -> Result<(), AkitaError>;
}

/// A row emitter: the trace-emission side of the streaming contract.
///
/// Emitters regenerate row `index` on demand. Implementations that step
/// forward cheaply (a machine trace advanced cycle by cycle, a streaming
/// iterator) pair with [`CheckpointSource`] so a block replay starts from
/// the nearest stored row instead of index zero.
pub trait RowEmitter<E: Field>: Send + Sync {
    /// Produce row `index` into `out` (exactly `width` elements).
    ///
    /// # Errors
    ///
    /// Returns an error when generation fails.
    fn emit_row(&self, index: usize, out: &mut [E]) -> Result<(), AkitaError>;
}

/// Materialized row table: the zero-emission source.
///
/// The proving pass reads stored rows and allocates nothing beyond the
/// chunk buffer. Useful for equivalence testing and as the fallback when
/// emission is more expensive than storage.
pub struct TableSource<E: Field> {
    rows: usize,
    width: usize,
    table: Vec<E>,
}

impl<E: Field> TableSource<E> {
    /// Construct from a flat row-major table of `rows * width` elements.
    ///
    /// # Errors
    ///
    /// Returns an error when the table geometry is invalid.
    pub fn new(rows: usize, width: usize, table: Vec<E>) -> Result<Self, AkitaError> {
        if rows.count_ones() != 1 || rows < 2 || width == 0 {
            return Err(AkitaError::InvalidSetup(
                "table source rows must be a power of two at least two with nonzero width".into(),
            ));
        }
        let expected = checked::product([rows, width])
            .ok_or_else(|| AkitaError::InvalidSetup("table source length overflow".into()))?;
        if table.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: table.len(),
            });
        }
        Ok(Self { rows, width, table })
    }

    /// The flat row-major table.
    #[must_use]
    pub fn table(&self) -> &[E] {
        &self.table
    }
}

impl<E: Field> RowSource<E> for TableSource<E> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn width(&self) -> usize {
        self.width
    }

    fn read_rows(&self, start: usize, count: usize, out: &mut [E]) -> Result<(), AkitaError> {
        let expected = checked::product([count, self.width]).ok_or(AkitaError::InvalidSize {
            expected: usize::MAX,
            actual: out.len(),
        })?;
        if out.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: out.len(),
            });
        }
        let offset = checked::product([start, self.width]).ok_or(AkitaError::InvalidSize {
            expected: usize::MAX,
            actual: start,
        })?;
        let end = checked::sum([offset, expected]).ok_or(AkitaError::InvalidSize {
            expected: usize::MAX,
            actual: usize::MAX,
        })?;
        if end > self.table.len() {
            return Err(AkitaError::InvalidSize {
                expected: self.table.len(),
                actual: end,
            });
        }
        out.copy_from_slice(&self.table[offset..end]);
        Ok(())
    }
}

/// Pure emission source: no rows are stored at all.
///
/// Every block read calls the emitter for each requested row. This is the
/// maximal separation of trace emission from the proving pass: the witness
/// builder supplies rows exactly when the kernel scans them, and the
/// kernel's memory is bounded by its cap alone.
pub struct EmissionSource<E: Field> {
    rows: usize,
    width: usize,
    emitter: Box<dyn RowEmitter<E>>,
}

impl<E: Field> EmissionSource<E> {
    /// Construct from a row count and an emitter.
    ///
    /// # Errors
    ///
    /// Returns an error when the geometry is invalid.
    pub fn new(
        rows: usize,
        width: usize,
        emitter: Box<dyn RowEmitter<E>>,
    ) -> Result<Self, AkitaError> {
        if rows.count_ones() != 1 || rows < 2 || width == 0 {
            return Err(AkitaError::InvalidSetup(
                "emission source rows must be a power of two at least two with nonzero width"
                    .into(),
            ));
        }
        Ok(Self {
            rows,
            width,
            emitter,
        })
    }
}

impl<E: Field> RowSource<E> for EmissionSource<E> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn width(&self) -> usize {
        self.width
    }

    fn read_rows(&self, start: usize, count: usize, out: &mut [E]) -> Result<(), AkitaError> {
        let width = self.width;
        let expected = checked::product([count, width]).ok_or(AkitaError::InvalidSize {
            expected: usize::MAX,
            actual: out.len(),
        })?;
        if out.len() != expected || start.checked_add(count).is_none_or(|end| end > self.rows) {
            return Err(AkitaError::InvalidSize {
                expected: self.rows,
                actual: out.len(),
            });
        }
        for row in 0..count {
            self.emitter
                .emit_row(start + row, &mut out[row * width..(row + 1) * width])?;
        }
        Ok(())
    }
}

/// Checkpointed emission source: one stored row every `stride` rows.
///
/// A block read starts from the last checkpoint at or before `start` and
/// replays forward with the emitter. The stored checkpoints are part of the
/// source's own memory, reported by [`Self::checkpoint_elements`]; callers
/// that enforce one budget across the whole pass add that to the kernel's
/// [`RamCap`].
pub struct CheckpointSource<E: Field> {
    rows: usize,
    width: usize,
    stride: usize,
    checkpoints: Vec<Vec<E>>,
    emitter: Box<dyn RowEmitter<E>>,
}

impl<E: Field> CheckpointSource<E> {
    /// Construct with checkpoints every `stride` rows (a power of two).
    ///
    /// Emits one checkpoint pass immediately; `emit_row` is called once per
    /// stored row.
    ///
    /// # Errors
    ///
    /// Returns an error when the geometry is invalid or a checkpoint
    /// emission fails.
    pub fn new(
        rows: usize,
        width: usize,
        stride: usize,
        emitter: Box<dyn RowEmitter<E>>,
    ) -> Result<Self, AkitaError> {
        if rows.count_ones() != 1
            || rows < 2
            || width == 0
            || stride == 0
            || stride.count_ones() != 1
        {
            return Err(AkitaError::InvalidSetup(
                "checkpoint source needs power-of-two rows and stride with nonzero width".into(),
            ));
        }
        let checkpoint_count = rows / stride;
        let mut checkpoints = Vec::with_capacity(checkpoint_count);
        for index in 0..checkpoint_count {
            let mut row = vec![E::zero(); width];
            emitter.emit_row(index * stride, &mut row)?;
            checkpoints.push(row);
        }
        Ok(Self {
            rows,
            width,
            stride,
            checkpoints,
            emitter,
        })
    }

    /// Field elements held by the stored checkpoints.
    #[must_use]
    pub fn checkpoint_elements(&self) -> usize {
        checked::product([self.checkpoints.len(), self.width]).unwrap_or(usize::MAX)
    }

    fn checkpoint_index(&self, row: usize) -> usize {
        row / self.stride
    }
}

impl<E: Field> RowSource<E> for CheckpointSource<E> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn width(&self) -> usize {
        self.width
    }

    fn read_rows(&self, start: usize, count: usize, out: &mut [E]) -> Result<(), AkitaError> {
        let width = self.width;
        let expected = checked::product([count, width]).ok_or(AkitaError::InvalidSize {
            expected: usize::MAX,
            actual: out.len(),
        })?;
        if out.len() != expected || start.checked_add(count).is_none_or(|end| end > self.rows) {
            return Err(AkitaError::InvalidSize {
                expected: self.rows,
                actual: out.len(),
            });
        }
        let anchor = self.checkpoint_index(start) * self.stride;
        for row in 0..count {
            let index = start + row;
            let slot = &mut out[row * width..(row + 1) * width];
            if index == anchor && index.is_multiple_of(self.stride) {
                let checkpoint = &self.checkpoints[index / self.stride];
                slot.copy_from_slice(checkpoint);
            } else {
                self.emitter.emit_row(index, slot)?;
            }
        }
        Ok(())
    }
}

/// The concrete pass schedule derived from a cap.
///
/// All element counts are field elements. The streaming rounds run block
/// scans; from `switch_round` on, the kernel holds the dense tables and folds
/// them in place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingPlan {
    /// Total sumcheck rounds (the row-domain logarithm).
    pub rounds: usize,
    /// Product factors per row (the degree bound).
    pub width: usize,
    /// First round served from materialized dense tables.
    pub switch_round: usize,
    /// Largest equality-prefix table: `2^switch_round` elements.
    pub eq_table_elements: usize,
    /// Dense tables after the switch: `width * rows >> switch_round`.
    pub dense_elements: usize,
    /// Rows read per source chunk: the chunk buffer is this times width.
    pub chunk_rows: usize,
    /// Peak kernel-held elements (excluding the source's own storage).
    pub peak_kernel_elements: usize,
}

/// Plan the streaming pass for `rows` rows of `width` factors under `cap`.
///
/// The switch round is the earliest round whose dense tables fit the cap;
/// the equality-prefix table at that round must also fit. The minimum
/// feasible cap is `max(2^s, width * rows >> s)` minimized over `s`, the
/// classic square-root floor.
///
/// # Errors
///
/// Returns an error when the geometry is invalid or the cap is below the
/// streaming floor; the error message carries the floor.
pub fn plan_streaming(rows: usize, width: usize, cap: RamCap) -> Result<StreamingPlan, AkitaError> {
    if rows.count_ones() != 1 || rows < 2 || width == 0 {
        return Err(AkitaError::InvalidSetup(
            "streaming rows must be a power of two at least two with nonzero width".into(),
        ));
    }
    let rounds = rows.trailing_zeros() as usize;
    let dense_at = |round: usize| -> usize { rows >> round };
    let switch_round = (0..=rounds)
        .find(|&round| checked::product([width, dense_at(round)]).is_some_and(|d| d <= cap.0))
        .ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "ram cap {} elements cannot hold {} dense tables of {} rows",
                cap.0, width, rows
            ))
        })?;
    let eq_table_elements = checked::pow2(switch_round)
        .ok_or_else(|| AkitaError::InvalidSetup("streaming equality table overflow".into()))?;
    if eq_table_elements > cap.0 {
        return Err(AkitaError::InvalidSetup(format!(
            "ram cap {} elements is below the streaming floor {} for {rows} rows of {width} factors",
            cap.0, RamCap::min_for(rows, width).0
        )));
    }
    let dense_elements = checked::product([width, dense_at(switch_round)])
        .ok_or_else(|| AkitaError::Internal("streaming dense table overflow".into()))?;
    let chunk_rows = (cap.0 / 4 / width).clamp(1, rows);
    let peak_kernel_elements = checked::sum([
        eq_table_elements,
        checked::product([chunk_rows, width]).unwrap_or(usize::MAX),
        2 * width,
        dense_elements,
        width,
    ])
    .ok_or_else(|| AkitaError::Internal("streaming footprint overflow".into()))?;
    Ok(StreamingPlan {
        rounds,
        width,
        switch_round,
        eq_table_elements,
        dense_elements,
        chunk_rows,
        peak_kernel_elements,
    })
}

/// The streaming product sumcheck kernel.
///
/// Serves the standard [`crate::SumcheckKernel`] interface for
/// `sum_{x in {0,1}^ell} prod_{k} p_k(x)` over a [`RowSource`], under an
/// explicit [`RamCap`]: block-scan rounds before the switch, dense in-place
/// folds after. The transcript grammar and round messages are identical to a
/// materialized product kernel over the same rows; only the memory profile
/// differs.
///
/// The kernel holds `Box<dyn RowSource<E>>`, so the emission policy
/// (stored, regenerated, or checkpointed) is decided by the caller's source
/// and can be swapped without touching the protocol.
pub struct StreamingProductKernel<E: Field + Fold> {
    source: Box<dyn RowSource<E>>,
    plan: StreamingPlan,
    claim: E,
    challenges: Vec<E>,
    dense: Option<Vec<Vec<E>>>,
    spare: Vec<E>,
    round: usize,
}

impl<E: Field + Fold> StreamingProductKernel<E> {
    /// Construct the kernel, planning the pass and computing the input claim
    /// by one full streaming pass over the source.
    ///
    /// # Errors
    ///
    /// Returns an error when the source geometry is invalid, the cap admits
    /// no schedule, or a source read fails.
    pub fn new(source: Box<dyn RowSource<E>>, cap: RamCap) -> Result<Self, AkitaError> {
        let rows = source.rows();
        let width = source.width();
        let plan = plan_streaming(rows, width, cap)?;
        let mut kernel = Self {
            source,
            plan,
            claim: E::zero(),
            challenges: Vec::new(),
            dense: None,
            spare: Vec::new(),
            round: 0,
        };
        kernel.claim = kernel.total_product_claim()?;
        if kernel.plan.switch_round == 0 {
            // The whole dense footprint fits the cap: no streaming rounds.
            kernel.materialize_dense()?;
        }
        Ok(kernel)
    }

    /// The planned pass schedule.
    #[must_use]
    pub fn plan(&self) -> &StreamingPlan {
        &self.plan
    }

    /// The row source behind the pass.
    #[must_use]
    pub fn source(&self) -> &dyn RowSource<E> {
        self.source.as_ref()
    }

    /// Mutable access to the source for callers that swap emission policy
    /// between phases.
    #[must_use]
    pub fn source_mut(&mut self) -> &mut dyn RowSource<E> {
        self.source.as_mut()
    }

    fn total_product_claim(&mut self) -> Result<E, AkitaError> {
        let width = self.plan.width;
        let chunk_rows = self.plan.chunk_rows;
        let mut buffer = vec![
            E::zero();
            checked::product([chunk_rows, width]).ok_or_else(|| {
                AkitaError::Internal("streaming chunk overflow".into())
            })?
        ];
        let mut claim = E::zero();
        let mut start = 0;
        while start < self.source.rows() {
            let count = chunk_rows.min(self.source.rows() - start);
            self.source
                .read_rows(start, count, &mut buffer[..count * width])?;
            for row in 0..count {
                let factors = &buffer[row * width..(row + 1) * width];
                claim += factors
                    .iter()
                    .copied()
                    .fold(E::one(), |product, value| product * value);
            }
            start += count;
        }
        Ok(claim)
    }

    /// One streaming round message: per-suffix block scan with equality
    /// prefix folds.
    ///
    /// Round `round` has bound coordinates `0..round`; the rows sharing one
    /// remaining suffix (coordinates `round+1..`) form contiguous blocks of
    /// `2^(round+1)` rows. Within a block the low `round` bits of the local
    /// index are the bound prefix (the equality-table index) and bit `round`
    /// is the current variable.
    fn streaming_round_message(&mut self, round: usize) -> Result<UnivariatePoly<E>, AkitaError> {
        let width = self.plan.width;
        let rows = self.source.rows();
        let block_rows = checked::pow2(round + 1)
            .ok_or_else(|| AkitaError::Internal("streaming block size overflow".into()))?;
        let blocks = rows / block_rows;
        let eq_table = EqPolynomial::evals(&self.challenges)?;
        if eq_table.len() != block_rows / 2 {
            return Err(AkitaError::Internal(
                "streaming equality table length mismatch".into(),
            ));
        }
        let prefix_mask = block_rows / 2 - 1;
        let chunk_rows = self.plan.chunk_rows.min(block_rows);
        let mut buffer = vec![
            E::zero();
            checked::product([chunk_rows, width]).ok_or_else(|| {
                AkitaError::Internal("streaming chunk overflow".into())
            })?
        ];
        // Slot v accumulates s(v) for the evaluation point v = 0..=width.
        let mut slots = vec![E::zero(); width + 1];
        let mut accumulators = vec![E::zero(); 2 * width];
        for block in 0..blocks {
            for accumulator in accumulators.iter_mut() {
                *accumulator = E::zero();
            }
            let block_start = block * block_rows;
            let mut offset = 0;
            while offset < block_rows {
                let count = chunk_rows.min(block_rows - offset);
                self.source
                    .read_rows(block_start + offset, count, &mut buffer[..count * width])?;
                for row in 0..count {
                    let local = offset + row;
                    let eq_weight = eq_table
                        .get(local & prefix_mask)
                        .copied()
                        .ok_or_else(|| AkitaError::Internal("streaming eq index".into()))?;
                    let current = (local >> round) & 1;
                    let factors = &buffer[row * width..(row + 1) * width];
                    for (lane, &value) in factors.iter().enumerate() {
                        accumulators[lane * 2 + current] += eq_weight * value;
                    }
                }
                offset += count;
            }
            // Interpolate each lane at the evaluation points and multiply.
            for (point, slot) in slots.iter_mut().enumerate() {
                let mut product = E::one();
                for lane in 0..width {
                    let low = accumulators[lane * 2];
                    let high = accumulators[lane * 2 + 1];
                    let value = if point == 0 {
                        low
                    } else {
                        let weight = E::from_u64(point as u64);
                        low + weight * (high - low)
                    };
                    product *= value;
                }
                *slot += product;
            }
        }
        Ok(UnivariatePoly::from_evals(&slots))
    }

    /// Materialize the dense tables for the post-switch rounds.
    fn materialize_dense(&mut self) -> Result<(), AkitaError> {
        let width = self.plan.width;
        let rows = self.source.rows();
        let bound = self.challenges.len();
        let block_rows = checked::pow2(bound)
            .ok_or_else(|| AkitaError::Internal("streaming dense block size overflow".into()))?;
        let blocks = rows / block_rows;
        let eq_table = EqPolynomial::evals(&self.challenges)?;
        let dense_len = rows >> bound;
        let mut dense = vec![vec![E::zero(); dense_len]; width];
        let chunk_rows = self.plan.chunk_rows.min(block_rows);
        let mut buffer = vec![
            E::zero();
            checked::product([chunk_rows, width]).ok_or_else(|| {
                AkitaError::Internal("streaming chunk overflow".into())
            })?
        ];
        let mut accumulators = vec![E::zero(); width];
        for block in 0..blocks {
            for accumulator in accumulators.iter_mut() {
                *accumulator = E::zero();
            }
            let block_start = block * block_rows;
            let mut offset = 0;
            while offset < block_rows {
                let count = chunk_rows.min(block_rows - offset);
                self.source
                    .read_rows(block_start + offset, count, &mut buffer[..count * width])?;
                for row in 0..count {
                    let local = offset + row;
                    let eq_weight = eq_table
                        .get(local)
                        .copied()
                        .ok_or_else(|| AkitaError::Internal("streaming eq index".into()))?;
                    let factors = &buffer[row * width..(row + 1) * width];
                    for (lane, &value) in factors.iter().enumerate() {
                        accumulators[lane] += eq_weight * value;
                    }
                }
                offset += count;
            }
            for (lane, table) in dense.iter_mut().enumerate() {
                table[block] = accumulators[lane];
            }
        }
        self.dense = Some(dense);
        Ok(())
    }

    /// One dense round message from the materialized tables.
    fn dense_round_message(&mut self, _round: usize) -> Result<UnivariatePoly<E>, AkitaError> {
        let width = self.plan.width;
        let dense = self
            .dense
            .as_ref()
            .ok_or_else(|| AkitaError::Internal("streaming dense tables absent".into()))?;
        let pairs = dense[0].len() / 2;
        let mut slots = vec![E::zero(); width + 1];
        for pair in 0..pairs {
            let even = 2 * pair;
            let odd = even + 1;
            for (point, slot) in slots.iter_mut().enumerate() {
                let weight = E::from_u64(point as u64);
                let mut product = E::one();
                for table in dense.iter() {
                    let low = table[even];
                    let high = table[odd];
                    product *= low + weight * (high - low);
                }
                *slot += product;
            }
        }
        Ok(UnivariatePoly::from_evals(&slots))
    }

    /// Fold every dense table at `challenge` in place.
    fn fold_dense(&mut self, challenge: E) -> Result<(), AkitaError> {
        let dense = self
            .dense
            .as_mut()
            .ok_or_else(|| AkitaError::Internal("streaming dense tables absent".into()))?;
        for table in dense.iter_mut() {
            fold_evals_with_spare(table, &mut self.spare, challenge);
        }
        Ok(())
    }
}

impl<E: Field + Fold> crate::SumcheckKernel<E> for StreamingProductKernel<E> {
    fn num_rounds(&self) -> usize {
        self.plan.rounds
    }

    fn degree_bound(&self) -> usize {
        self.plan.width
    }

    fn input_claim(&self) -> E {
        self.claim
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        _claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        if round != self.round {
            return Err(AkitaError::Internal(
                "streaming kernel round index out of step".into(),
            ));
        }
        let message = if round < self.plan.switch_round {
            self.streaming_round_message(round)
        } else {
            self.dense_round_message(round)
        }?;
        Ok(message)
    }

    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round != self.round {
            return Err(AkitaError::Internal(
                "streaming kernel bind round index out of step".into(),
            ));
        }
        self.challenges.push(challenge);
        self.round += 1;
        if self.round == self.plan.switch_round && self.plan.switch_round <= self.plan.rounds {
            self.materialize_dense()?;
        } else if self.dense.is_some() {
            self.fold_dense(challenge)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.round != self.plan.rounds {
            return Err(AkitaError::Internal(
                "streaming kernel finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}
