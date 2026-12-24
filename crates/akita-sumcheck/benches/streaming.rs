//! Streaming-pass benchmarks: materialized product kernel versus the
//! RAM-capped streaming kernel at several caps, through the canonical runner.
//!
//! Each case proves one product sumcheck over `2^log_rows` rows of `width`
//! factors from a pure emission source (no stored rows at all on the
//! streaming side; the dense reference pays full materialization). Timing
//! covers kernel construction (claim pass) and the full `prove_sumcheck` run.
#![cfg(feature = "streaming")]

use akita_sumcheck::{
    prove_sumcheck, EmissionSource, RamCap, RowEmitter, StreamingProductKernel, SumcheckKernel,
    SumcheckProverChannel, SumcheckRole, SumcheckShape,
};
use akita_transcript::{
    ext_challenge, new_prover_channel, ProtocolSiteId, ProverChannel, SITE_FAMILY_SUMCHECK,
};
use jolt_field::{One, Prime128Offset275 as F, Ring, Zero};
use jolt_poly::UnivariatePoly;
use std::time::Instant;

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

/// Deterministic rows: small values, cheap to regenerate on every pass.
struct BenchEmitter;

impl RowEmitter<F> for BenchEmitter {
    fn emit_row(&self, index: usize, out: &mut [F]) -> Result<(), akita_error::AkitaError> {
        for (lane, slot) in out.iter_mut().enumerate() {
            let mixed =
                (index as u64).wrapping_mul(2_654_435_761) ^ (lane as u64).wrapping_mul(40_503);
            *slot = F::from_u64(mixed % 9_973 + 1);
        }
        Ok(())
    }
}

/// Materialized reference kernel over the same rows.
struct DenseProductKernel {
    tables: Vec<Vec<F>>,
    claim: F,
}

impl DenseProductKernel {
    fn new(rows: usize, width: usize) -> Self {
        let tables: Vec<Vec<F>> = (0..width)
            .map(|lane| {
                (0..rows)
                    .map(|row| {
                        let mixed = (row as u64).wrapping_mul(2_654_435_761)
                            ^ (lane as u64).wrapping_mul(40_503);
                        F::from_u64(mixed % 9_973 + 1)
                    })
                    .collect()
            })
            .collect();
        let claim = (0..rows)
            .map(|row| {
                (0..width)
                    .map(|lane| tables[lane][row])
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
            akita_sumcheck::fold_evals_in_place(table, challenge);
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), akita_error::AkitaError> {
        Ok(())
    }
}

fn run_case(label: &str, rows: usize, width: usize, caps: &[usize]) {
    let rounds = rows.trailing_zeros() as usize;
    let shape = SumcheckShape::new(rounds, width).unwrap();
    let floor = RamCap::min_for(rows, width).0;

    // Materialized reference.
    let start = Instant::now();
    let mut dense = DenseProductKernel::new(rows, width);
    let build_dense = start.elapsed();
    let start = Instant::now();
    let mut dense_channel = TestProverChannel {
        state: new_prover_channel(b"bench-streaming"),
        invocation: 1,
    };
    let (dense_point, dense_claim) =
        prove_sumcheck(&mut dense, &mut dense_channel, shape, 1).expect("dense reference proves");
    let prove_dense = start.elapsed();
    let dense_elems = width * rows;
    println!(
        "{label}: rows={rows} width={width} dense: build={build_dense:?} prove={prove_dense:?} footprint={dense_elems} elems"
    );

    for cap in caps.iter().copied().filter(|&c| c >= floor) {
        let start = Instant::now();
        let source =
            EmissionSource::new(rows, width, Box::new(BenchEmitter)).expect("emission source");
        let mut kernel = StreamingProductKernel::new(Box::new(source), RamCap::from_elements(cap))
            .expect("streaming kernel plans");
        let build_streaming = start.elapsed();
        let plan = kernel.plan().clone();
        let start = Instant::now();
        let mut channel = TestProverChannel {
            state: new_prover_channel(b"bench-streaming"),
            invocation: 1,
        };
        let (point, claim) =
            prove_sumcheck(&mut kernel, &mut channel, shape, 1).expect("streaming kernel proves");
        let prove_streaming = start.elapsed();
        assert_eq!(point, dense_point, "point drift at cap {cap}");
        assert_eq!(claim, dense_claim, "claim drift at cap {cap}");
        println!(
            "{label}: cap={cap} elems switch=round {switch} streaming={switch}/{rounds} rounds: build={build_streaming:?} prove={prove_streaming:?} peak={peak} elems ({ratio:.1}% of dense footprint)",
            ratio = 100.0 * plan.peak_kernel_elements as f64 / dense_elems as f64,
            peak = plan.peak_kernel_elements,
            switch = plan.switch_round,
        );
    }
}

fn main() {
    let log_rows: usize = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(18);
    let width: usize = std::env::args()
        .nth(2)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(3);
    let rows = 1usize << log_rows;
    let floor = RamCap::min_for(rows, width).0;
    // Caps: the sqrt floor, a sqrt-sized cap, and a quarter of the dense
    // footprint (when large enough to differ from the floor).
    let mut caps = vec![floor, floor * 4, (width * rows) / 4];
    caps.sort_unstable();
    caps.dedup();
    run_case("product", rows, width, &caps);
}
