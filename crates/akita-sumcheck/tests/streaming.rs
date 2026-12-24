//! Streaming-pass integration tests: equivalence, cap enforcement, emission
//! separation, and tamper detection through the canonical runner.
#![cfg(feature = "streaming")]

use akita_algebra::poly::multilinear_eval;
use akita_sumcheck::{
    fold_evals_in_place, plan_streaming, prove_sumcheck, run_sumcheck, verify_sumcheck,
    CheckpointSource, EmissionSource, RamCap, RowEmitter, RowSource, StreamingProductKernel,
    SumcheckInstanceVerifier, SumcheckKernel, SumcheckObserver, SumcheckProverChannel,
    SumcheckRole, SumcheckShape, SumcheckSpec, SumcheckVerifierChannel, TableSource,
};
use akita_transcript::{
    ext_challenge, new_prover_channel, new_verifier_channel, ProtocolSiteId, ProverChannel,
    VerifierChannel, SITE_FAMILY_SUMCHECK,
};
use jolt_field::{Field, One, Prime128Offset275 as F, Ring, Zero};
use jolt_poly::UnivariatePoly;
use std::sync::atomic::{AtomicUsize, Ordering};

const ROWS: usize = 32;
const WIDTH: usize = 3;

/// Deterministic small values so debug-mode arithmetic stays fast.
fn row_value(row: usize, lane: usize) -> F {
    let mixed = (row as u64).wrapping_mul(2_654_435_761) ^ (lane as u64).wrapping_mul(40_503);
    F::from_u64(mixed % 9_973 + 1)
}

fn materialize(rows: usize, width: usize) -> Vec<F> {
    (0..rows)
        .flat_map(|row| (0..width).map(move |lane| row_value(row, lane)))
        .collect()
}

struct SyntheticEmitter;

impl RowEmitter<F> for SyntheticEmitter {
    fn emit_row(&self, index: usize, out: &mut [F]) -> Result<(), akita_error::AkitaError> {
        for (lane, slot) in out.iter_mut().enumerate() {
            *slot = row_value(index, lane);
        }
        Ok(())
    }
}

/// A row source that reports every read through shared atomic counters.
struct CountingSource<S> {
    inner: S,
    reads: AtomicUsize,
    rows_read: AtomicUsize,
    largest_read: AtomicUsize,
}

impl<S> CountingSource<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            reads: AtomicUsize::new(0),
            rows_read: AtomicUsize::new(0),
            largest_read: AtomicUsize::new(0),
        }
    }
}

impl<E: Field, S: RowSource<E>> RowSource<E> for CountingSource<S> {
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    fn width(&self) -> usize {
        self.inner.width()
    }

    fn read_rows(
        &self,
        start: usize,
        count: usize,
        out: &mut [E],
    ) -> Result<(), akita_error::AkitaError> {
        self.inner.read_rows(start, count, out)?;
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.rows_read.fetch_add(count, Ordering::Relaxed);
        self.largest_read.fetch_max(count, Ordering::Relaxed);
        Ok(())
    }
}

/// A row source whose rows drift once the total read volume passes the
/// kernel's initial claim pass, modeling a re-generated trace that no longer
/// matches its recorded claim.
struct DriftingSource {
    rows: usize,
    width: usize,
    rows_read: AtomicUsize,
}

impl DriftingSource {
    fn new(rows: usize, width: usize) -> Self {
        Self {
            rows,
            width,
            rows_read: AtomicUsize::new(0),
        }
    }
}

impl RowSource<F> for DriftingSource {
    fn rows(&self) -> usize {
        self.rows
    }

    fn width(&self) -> usize {
        self.width
    }

    fn read_rows(
        &self,
        start: usize,
        count: usize,
        out: &mut [F],
    ) -> Result<(), akita_error::AkitaError> {
        for row in 0..count {
            for lane in 0..self.width {
                out[row * self.width + lane] = row_value(start + row, lane);
            }
        }
        let seen = self.rows_read.fetch_add(count, Ordering::Relaxed) + count;
        if seen > self.rows {
            // Every read after the initial claim pass is drifted.
            out[0] += F::one();
        }
        Ok(())
    }
}

/// Materialized reference kernel: the product sumcheck with full tables.
struct DenseProductKernel {
    tables: Vec<Vec<F>>,
    claim: F,
}

impl DenseProductKernel {
    fn new(tables: Vec<Vec<F>>) -> Self {
        let claim = (0..tables[0].len())
            .map(|index| {
                tables
                    .iter()
                    .map(|table| table[index])
                    .fold(F::one(), |product, value| product * value)
            })
            .fold(F::zero(), |sum, value| sum + value);
        Self { tables, claim }
    }
}

impl SumcheckKernel<F> for DenseProductKernel {
    fn num_rounds(&self) -> usize {
        self.tables[0].len().trailing_zeros() as usize
    }

    fn degree_bound(&self) -> usize {
        self.tables.len()
    }

    fn input_claim(&self) -> F {
        self.claim
    }

    fn round_polynomial(
        &mut self,
        _round: usize,
        _claim: F,
    ) -> Result<UnivariatePoly<F>, akita_error::AkitaError> {
        let width = self.tables.len();
        let pairs = self.tables[0].len() / 2;
        let mut slots = vec![F::zero(); width + 1];
        for pair in 0..pairs {
            let even = 2 * pair;
            let odd = even + 1;
            for (point, slot) in slots.iter_mut().enumerate() {
                let weight = F::from_u64(point as u64);
                let mut product = F::one();
                for table in &self.tables {
                    let low = table[even];
                    let high = table[odd];
                    product *= low + weight * (high - low);
                }
                *slot += product;
            }
        }
        Ok(UnivariatePoly::from_evals(&slots))
    }

    fn bind_challenge(
        &mut self,
        _round: usize,
        challenge: F,
    ) -> Result<(), akita_error::AkitaError> {
        for table in &mut self.tables {
            fold_evals_in_place(table, challenge);
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), akita_error::AkitaError> {
        Ok(())
    }
}

struct ProductVerifier {
    tables: Vec<Vec<F>>,
    claim: F,
    rounds: usize,
}

impl SumcheckInstanceVerifier<F> for ProductVerifier {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn degree_bound(&self) -> usize {
        self.tables.len()
    }

    fn input_claim(&self) -> F {
        self.claim
    }

    fn expected_output_claim(&self, challenges: &[F]) -> Result<F, akita_error::AkitaError> {
        let mut product = F::one();
        for table in &self.tables {
            product *= multilinear_eval(table, challenges)?;
        }
        Ok(product)
    }
}

struct TestProverChannel {
    state: ProverChannel,
    invocation: u32,
}

impl SumcheckProverChannel<F> for TestProverChannel {
    fn state_mut(&mut self) -> &mut ProverChannel {
        &mut self.state
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            invocation: self.invocation,
            round,
            group: invocation,
            detail: role as u32,
            ..ProtocolSiteId::default()
        }
    }

    fn round_challenge(
        &mut self,
        invocation: u32,
        round: u32,
    ) -> Result<F, akita_error::AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        ext_challenge::<F, _>(&mut self.state, site)
    }
}

/// Verifier-side channel for replay tests.
struct VerifierBackedChannel<'proof> {
    state: VerifierChannel<'proof>,
    invocation: u32,
}

impl<'proof> SumcheckVerifierChannel<'proof, F> for VerifierBackedChannel<'proof> {
    fn state_mut(&mut self) -> &mut VerifierChannel<'proof> {
        &mut self.state
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            invocation: self.invocation,
            round,
            group: invocation,
            detail: role as u32,
            ..ProtocolSiteId::default()
        }
    }

    fn round_challenge(
        &mut self,
        invocation: u32,
        round: u32,
    ) -> Result<F, akita_error::AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        ext_challenge::<F, _>(&mut self.state, site)
    }
}

fn prove_table_source(cap: usize, session: &[u8], invocation: u32) -> Vec<u8> {
    let table = materialize(ROWS, WIDTH);
    let source = TableSource::new(ROWS, WIDTH, table).unwrap();
    let mut kernel =
        StreamingProductKernel::new(Box::new(source), RamCap::from_elements(cap)).unwrap();
    let mut channel = TestProverChannel {
        state: new_prover_channel(session),
        invocation,
    };
    prove_sumcheck(
        &mut kernel,
        &mut channel,
        SumcheckShape::new(5, WIDTH).unwrap(),
        invocation,
    )
    .unwrap();
    channel.state.narg_string().to_vec()
}

#[test]
fn plan_reports_sqrt_floor_and_switch() {
    // rows = 2^5, width = 3: dense at round s is 3 * 32 >> s and the
    // equality table is 2^s. The floor is min over s of the max of the two.
    let floor = RamCap::min_for(ROWS, WIDTH);
    assert_eq!(
        floor.0, 12,
        "floor: min over s of max(2^s, 3*32>>s) = 12 at s=3"
    );
    assert_eq!(
        plan_streaming(ROWS, WIDTH, RamCap::from_elements(12))
            .unwrap()
            .switch_round,
        3
    );
    assert_eq!(
        plan_streaming(ROWS, WIDTH, RamCap::from_elements(48))
            .unwrap()
            .switch_round,
        1
    );
    assert_eq!(
        plan_streaming(ROWS, WIDTH, RamCap::from_elements(200))
            .unwrap()
            .switch_round,
        0
    );
    assert!(
        plan_streaming(ROWS, WIDTH, RamCap::from_elements(8)).is_err(),
        "cap 8 is below the floor 12"
    );
}

#[test]
fn ram_cap_converts_mib() {
    let cap = RamCap::from_mib(4, 16).unwrap();
    assert_eq!(cap.0, 4 * 1024 * 1024 / 16);
    assert!(RamCap::from_mib(4, 24).is_err());
}

#[test]
fn streaming_matches_dense_reference_bytes() {
    let dense_tables: Vec<Vec<F>> = (0..WIDTH)
        .map(|lane| (0..ROWS).map(|row| row_value(row, lane)).collect())
        .collect();
    let mut reference = DenseProductKernel::new(dense_tables);
    let mut reference_channel = TestProverChannel {
        state: new_prover_channel(b"streaming-equiv"),
        invocation: 1,
    };
    let shape = SumcheckShape::new(5, WIDTH).unwrap();
    let (reference_point, reference_claim) =
        prove_sumcheck(&mut reference, &mut reference_channel, shape, 1).unwrap();
    let reference_proof = reference_channel.state.narg_string().to_vec();

    for cap in [12usize, 24, 48, 200] {
        let table = materialize(ROWS, WIDTH);
        let source = TableSource::new(ROWS, WIDTH, table).unwrap();
        let mut kernel =
            StreamingProductKernel::new(Box::new(source), RamCap::from_elements(cap)).unwrap();
        let mut channel = TestProverChannel {
            state: new_prover_channel(b"streaming-equiv"),
            invocation: 1,
        };
        let (point, claim) = prove_sumcheck(&mut kernel, &mut channel, shape, 1).unwrap();
        assert_eq!(point, reference_point, "cap {cap}: point drift");
        assert_eq!(claim, reference_claim, "cap {cap}: claim drift");
        assert_eq!(
            channel.state.narg_string(),
            reference_proof.as_slice(),
            "cap {cap}: proof bytes differ from the materialized kernel"
        );
    }
}

#[test]
fn streaming_roundtrip_verifies_against_oracle() {
    let table = materialize(ROWS, WIDTH);
    let source = TableSource::new(ROWS, WIDTH, table.clone()).unwrap();
    let mut kernel =
        StreamingProductKernel::new(Box::new(source), RamCap::from_elements(24)).unwrap();
    let claim = SumcheckKernel::input_claim(&kernel);
    let mut prover = TestProverChannel {
        state: new_prover_channel(b"streaming-oracle"),
        invocation: 4,
    };
    let (point, _) = prove_sumcheck(
        &mut kernel,
        &mut prover,
        SumcheckShape::new(5, WIDTH).unwrap(),
        4,
    )
    .unwrap();
    let proof = prover.state.narg_string().to_vec();

    let dense_tables: Vec<Vec<F>> = (0..WIDTH)
        .map(|lane| (0..ROWS).map(|row| row_value(row, lane)).collect())
        .collect();
    let verifier = ProductVerifier {
        tables: dense_tables,
        claim,
        rounds: 5,
    };
    let mut channel = VerifierBackedChannel {
        state: new_verifier_channel(b"streaming-oracle", &proof),
        invocation: 4,
    };
    let replayed = verify_sumcheck(
        &verifier,
        &mut channel,
        SumcheckShape::new(5, WIDTH).unwrap(),
        4,
    )
    .unwrap();
    assert_eq!(replayed, point);
    assert!(channel.state.check_eof().is_ok());
}

#[test]
fn emission_and_checkpoint_sources_match_table_source() {
    let reference = prove_table_source(12, b"streaming-sources", 2);

    let emission = {
        let source = EmissionSource::new(ROWS, WIDTH, Box::new(SyntheticEmitter)).unwrap();
        let mut kernel =
            StreamingProductKernel::new(Box::new(source), RamCap::from_elements(12)).unwrap();
        let mut channel = TestProverChannel {
            state: new_prover_channel(b"streaming-sources"),
            invocation: 2,
        };
        prove_sumcheck(
            &mut kernel,
            &mut channel,
            SumcheckShape::new(5, WIDTH).unwrap(),
            2,
        )
        .unwrap();
        channel.state.narg_string().to_vec()
    };
    assert_eq!(emission, reference, "pure emission drifts from the table");

    let checkpoints = {
        let source = CheckpointSource::new(ROWS, WIDTH, 4, Box::new(SyntheticEmitter)).unwrap();
        assert_eq!(source.checkpoint_elements(), 8 * WIDTH);
        let mut kernel =
            StreamingProductKernel::new(Box::new(source), RamCap::from_elements(12)).unwrap();
        let mut channel = TestProverChannel {
            state: new_prover_channel(b"streaming-sources"),
            invocation: 2,
        };
        prove_sumcheck(
            &mut kernel,
            &mut channel,
            SumcheckShape::new(5, WIDTH).unwrap(),
            2,
        )
        .unwrap();
        channel.state.narg_string().to_vec()
    };
    assert_eq!(
        checkpoints, reference,
        "checkpoint replay drifts from the table"
    );
}

#[test]
fn drifting_rows_are_rejected_by_the_claim_check() {
    let mut kernel = StreamingProductKernel::new(
        Box::new(DriftingSource::new(ROWS, WIDTH)),
        RamCap::from_elements(12),
    )
    .unwrap();
    // The kernel computed its claim in the constructor; every later read
    // drifts, so the first round message must contradict the claim.
    let mut channel = TestProverChannel {
        state: new_prover_channel(b"streaming-drift"),
        invocation: 9,
    };
    let result = prove_sumcheck(
        &mut kernel,
        &mut channel,
        SumcheckShape::new(5, WIDTH).unwrap(),
        9,
    );
    assert!(
        matches!(result, Err(akita_error::AkitaError::InvalidInput(_))),
        "drifted rows must contradict the input claim"
    );
}

#[test]
fn observer_bounds_streaming_reads_to_blocks() {
    // The observer snapshots the shared read counter at each round start;
    // every streaming round then scans exactly `rows` rows, dense rounds
    // none, and the final materialization pass scans `rows` once.
    let table = materialize(ROWS, WIDTH);
    let counting = CountingSource::new(TableSource::new(ROWS, WIDTH, table).unwrap());
    let reads = std::sync::Arc::new(AtomicUsize::new(0));
    struct SnapshotObserver {
        reads: std::sync::Arc<AtomicUsize>,
        snapshots: Vec<usize>,
    }
    impl SumcheckObserver<F> for SnapshotObserver {
        fn round_started(&mut self, _round: usize) -> Result<(), akita_error::AkitaError> {
            self.snapshots.push(self.reads.load(Ordering::Relaxed));
            Ok(())
        }
    }

    // Mirror the source reads into the observer's counter.
    struct MirroringSource<S> {
        inner: CountingSource<S>,
        mirror: std::sync::Arc<AtomicUsize>,
    }
    impl<E: Field, S: RowSource<E>> RowSource<E> for MirroringSource<S> {
        fn rows(&self) -> usize {
            self.inner.rows()
        }
        fn width(&self) -> usize {
            self.inner.width()
        }
        fn read_rows(
            &self,
            start: usize,
            count: usize,
            out: &mut [E],
        ) -> Result<(), akita_error::AkitaError> {
            self.inner.read_rows(start, count, out)?;
            self.mirror.fetch_add(count, Ordering::Relaxed);
            Ok(())
        }
    }

    let source = MirroringSource {
        inner: counting,
        mirror: std::sync::Arc::clone(&reads),
    };
    let plan = plan_streaming(ROWS, WIDTH, RamCap::from_elements(24)).unwrap();
    assert_eq!(plan.switch_round, 2);
    let mut kernel =
        StreamingProductKernel::new(Box::new(source), RamCap::from_elements(24)).unwrap();
    let mut channel = TestProverChannel {
        state: new_prover_channel(b"streaming-observer"),
        invocation: 6,
    };
    let mut observer = SnapshotObserver {
        reads: std::sync::Arc::clone(&reads),
        snapshots: Vec::new(),
    };
    run_sumcheck::<F, F, _, _>(
        &mut akita_sumcheck::StandardLane(&mut kernel),
        &mut channel,
        SumcheckSpec::standard(SumcheckShape::new(5, WIDTH).unwrap()),
        6,
        &mut observer,
    )
    .unwrap();

    // Read timeline: claim pass 32 rows; round 0 (streaming) scans 32; round 1
    // (streaming) scans 32 and its bind materializes the dense tables with
    // one more 32-row pass; rounds 2..4 are dense and read nothing.
    // Snapshots at each round start: [32, 64, 128, 128, 128].
    assert_eq!(
        observer.snapshots,
        vec![32, 64, 128, 128, 128],
        "each streaming round scans the full domain once; dense rounds read nothing"
    );
    assert_eq!(reads.load(Ordering::Relaxed), 128);
}

#[test]
fn malformed_geometry_is_rejected() {
    assert!(TableSource::new(3, WIDTH, vec![F::zero(); 9]).is_err());
    assert!(plan_streaming(0, WIDTH, RamCap::from_elements(64)).is_err());
    assert!(plan_streaming(ROWS, 0, RamCap::from_elements(64)).is_err());
    assert!(EmissionSource::new(12, WIDTH, Box::new(SyntheticEmitter)).is_err());
}
