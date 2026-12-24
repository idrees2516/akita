//! One canonical sumcheck round loop for every kernel grammar and point order.
//!
//! Akita invokes the sumcheck protocol from many protocol sites: Stage 1
//! product and leaf sumchecks, the fused range-norm standard sumcheck, Stage 2
//! relation/range-image folding, Stage 3 setup-product transport, setup-batch
//! contraction, and extension-opening reduction. Historically those sites shared
//! two hand-maintained driver loops — one per round-message grammar — that
//! duplicated the claim binding, round-body exchange, challenge draw, claim
//! advancement, and kernel round bookkeeping.
//!
//! This module is the single round loop behind both grammars. A
//! [`SumcheckSpec`] fixes the round-message grammar
//! ([`SumcheckKind::Standard`] compressed messages whose linear term the
//! verifier recovers from the running claim, or [`SumcheckKind::EqFactored`]
//! omitted-constant messages advanced through the current equality
//! coordinate) and the variable binding order ([`PointOrder`]). Every
//! transcript interaction is an explicit step of the loop, and an optional
//! [`SumcheckObserver`] receives one hook per step: input-claim binding, round
//! start, round-body exchange, challenge draw, and completion.
//!
//! Point order. Rounds bind one multilinear coordinate each. The round order
//! and the little-endian coordinate order coincide for
//! [`PointOrder::LsbFirst`] — round `i` binds point coordinate `i`, which is
//! the convention of every existing Akita kernel and of
//! [`akita_algebra::poly::multilinear_eval`]. A [`PointOrder::MsbFirst`]
//! instance binds the most significant coordinate first; the runner still
//! reports the final point in canonical little-endian order, so verifier-side
//! multilinear evaluation does not need to know the prover's binding order.
//! The transcript grammar is identical either way: only the interpretation
//! of each challenge as a point coordinate changes.
//!
//! The public drivers in [`crate::proof_stream`] remain the canonical entry
//! points for the two kernel traits; they construct a lane around the kernel
//! and delegate to [`run_sumcheck`] here. New call sites that need an
//! observer or a non-default point order call the runner directly with a
//! lane or a bespoke [`UnifiedSumcheckKernel`] implementation.

use crate::advance_eq_factored_claim;
use crate::proof_stream::{
    SumcheckProverChannel, SumcheckRole, SumcheckShape, SumcheckVerifierChannel,
};
use crate::traits::{EqFactoredSumcheckKernel, SumcheckKernel};
use akita_error::AkitaError;
use akita_transcript::{exchange_extension_group, extension_slots, public_extensions};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use jolt_poly::{CompressedPoly, OmittedConstantPoly, UnivariatePoly};
use std::slice;

/// Variable binding order of the rounds relative to the final point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointOrder {
    /// Round `i` binds point coordinate `i` (little-endian). Every existing
    /// Akita kernel binds in this order, so round order and canonical point
    /// order coincide.
    LsbFirst,
    /// Round `i` binds point coordinate `num_rounds - 1 - i` (big-endian).
    /// The runner reports the final point in canonical little-endian order.
    MsbFirst,
}

impl PointOrder {
    /// The round index that binds point coordinate `coordinate` for an
    /// `num_rounds`-round sumcheck.
    #[must_use]
    pub fn round_of(self, coordinate: usize, num_rounds: usize) -> usize {
        match self {
            Self::LsbFirst => coordinate,
            Self::MsbFirst => num_rounds - 1 - coordinate,
        }
    }
}

/// Round-message grammar of one sumcheck invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumcheckKind {
    /// Compressed standard messages: the prover omits the linear term and the
    /// verifier recovers it from the running claim.
    Standard,
    /// Equality-factored messages: the round polynomial is
    /// `eq(tau, X) * q(X)` and the prover sends `q` with its constant term
    /// omitted; the verifier recovers the constant from the running claim and
    /// `tau`.
    EqFactored,
}

/// Spec of one sumcheck invocation: shape, grammar, and point order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumcheckSpec {
    shape: SumcheckShape,
    kind: SumcheckKind,
    order: PointOrder,
}

impl SumcheckSpec {
    /// Construct a checked spec.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying shape is not representable.
    pub fn new(
        num_rounds: usize,
        degree_bound: usize,
        kind: SumcheckKind,
        order: PointOrder,
    ) -> Result<Self, AkitaError> {
        Ok(Self {
            shape: SumcheckShape::new(num_rounds, degree_bound)?,
            kind,
            order,
        })
    }

    /// A spec for the standard grammar in the legacy little-endian order.
    #[must_use]
    pub fn standard(shape: SumcheckShape) -> Self {
        Self {
            shape,
            kind: SumcheckKind::Standard,
            order: PointOrder::LsbFirst,
        }
    }

    /// A spec for the equality-factored grammar in the legacy order.
    #[must_use]
    pub fn eq_factored(shape: SumcheckShape) -> Self {
        Self {
            shape,
            kind: SumcheckKind::EqFactored,
            order: PointOrder::LsbFirst,
        }
    }

    /// Round and degree shape of the invocation.
    #[must_use]
    pub const fn shape(self) -> SumcheckShape {
        self.shape
    }

    /// Round-message grammar of the invocation.
    #[must_use]
    pub const fn kind(self) -> SumcheckKind {
        self.kind
    }

    /// Variable binding order of the rounds.
    #[must_use]
    pub const fn order(self) -> PointOrder {
        self.order
    }

    fn validate_instance(self, num_rounds: usize, degree_bound: usize) -> Result<(), AkitaError> {
        self.shape.validate_instance(num_rounds, degree_bound)
    }
}

/// One round message in either grammar, self-describing its advancement data.
pub enum RoundMessage<E: Field> {
    /// Standard round polynomial together with the compressed body that the
    /// transcript exchange emits for it.
    Standard(UnivariatePoly<E>),
    /// Equality-factored inner polynomial `q` and the equality coordinate
    /// `tau` of this round.
    EqFactored {
        /// Equality coordinate `tau` of the current round.
        tau: E,
        /// Inner polynomial with its constant term omitted.
        inner: OmittedConstantPoly<E>,
    },
}

/// Kernel interface driven by the canonical round loop.
///
/// Lane adapters below implement this for both existing kernel traits, so a
/// [`SumcheckKernel`] or an [`EqFactoredSumcheckKernel`] runs through the
/// loop unchanged.
pub trait UnifiedSumcheckKernel<E: Field> {
    /// Number of rounds (variables bound by the sumcheck).
    fn num_rounds(&self) -> usize;

    /// Maximum allowed degree of each round message.
    fn degree_bound(&self) -> usize;

    /// The initial claimed sum proved by the instance.
    fn input_claim(&self) -> E;

    /// Compute the round message for `round` given the running claim.
    fn round_message(&mut self, round: usize, claim: E) -> Result<RoundMessage<E>, AkitaError>;

    /// Ingest the verifier challenge for `round`.
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError>;

    /// End-of-protocol hook after the last challenge is ingested.
    fn finish(&mut self) -> Result<(), AkitaError>;
}

/// Lane adapting a [`SumcheckKernel`] to the canonical round loop.
pub struct StandardLane<'a, P: ?Sized>(pub &'a mut P);

impl<E: Field, P: SumcheckKernel<E> + ?Sized> UnifiedSumcheckKernel<E> for StandardLane<'_, P> {
    fn num_rounds(&self) -> usize {
        SumcheckKernel::num_rounds(self.0)
    }

    fn degree_bound(&self) -> usize {
        SumcheckKernel::degree_bound(self.0)
    }

    fn input_claim(&self) -> E {
        SumcheckKernel::input_claim(self.0)
    }

    fn round_message(&mut self, round: usize, claim: E) -> Result<RoundMessage<E>, AkitaError> {
        Ok(RoundMessage::Standard(SumcheckKernel::round_polynomial(
            self.0, round, claim,
        )?))
    }

    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        SumcheckKernel::bind_challenge(self.0, round, challenge)
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        SumcheckKernel::finish(self.0)
    }
}

/// Lane adapting an [`EqFactoredSumcheckKernel`] to the canonical round loop.
pub struct EqFactoredLane<'a, P: ?Sized>(pub &'a mut P);

impl<E: Field, P: EqFactoredSumcheckKernel<E> + ?Sized> UnifiedSumcheckKernel<E>
    for EqFactoredLane<'_, P>
{
    fn num_rounds(&self) -> usize {
        EqFactoredSumcheckKernel::num_rounds(self.0)
    }

    fn degree_bound(&self) -> usize {
        EqFactoredSumcheckKernel::degree_bound(self.0)
    }

    fn input_claim(&self) -> E {
        EqFactoredSumcheckKernel::input_claim(self.0)
    }

    fn round_message(&mut self, round: usize, claim: E) -> Result<RoundMessage<E>, AkitaError> {
        let inner = EqFactoredSumcheckKernel::round_polynomial(self.0, round, claim)?;
        Ok(RoundMessage::EqFactored {
            tau: EqFactoredSumcheckKernel::current_tau(self.0),
            inner,
        })
    }

    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        EqFactoredSumcheckKernel::bind_challenge(self.0, round, challenge)
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        EqFactoredSumcheckKernel::finish(self.0)
    }
}

/// Per-step observer hooks for one sumcheck invocation.
///
/// The runner calls these at each transcript interaction. The hooks are
/// observational: they may report and measure, and errors they return abort
/// the run, but they never alter the transcript sequence.
pub trait SumcheckObserver<E: Field> {
    /// The input claim was bound as a public value.
    fn claim_bound(&mut self, claim: E) -> Result<(), AkitaError> {
        let _ = claim;
        Ok(())
    }

    /// Round `round` is starting; its message has not been computed yet.
    fn round_started(&mut self, round: usize) -> Result<(), AkitaError> {
        let _ = round;
        Ok(())
    }

    /// The compressed round body was exchanged with the transcript.
    fn body_exchanged(&mut self, round: usize, coefficients: &[E]) -> Result<(), AkitaError> {
        let _ = (round, coefficients);
        Ok(())
    }

    /// The verifier challenge for `round` was drawn and bound.
    fn challenge_bound(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        let _ = (round, challenge);
        Ok(())
    }

    /// All rounds completed; `point` is the canonical little-endian
    /// challenge point and `output_claim` the final claim.
    fn finished(&mut self, point: &[E], output_claim: E) -> Result<(), AkitaError> {
        let _ = (point, output_claim);
        Ok(())
    }
}

/// The default no-op observer.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoObserver;

impl<E: Field> SumcheckObserver<E> for NoObserver {}

/// Outcome of one prover-side sumcheck run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumcheckOutcome<E: Field> {
    /// Fiat--Shamir point in canonical little-endian coordinate order.
    pub point: Vec<E>,
    /// Challenges in the order the rounds bound them.
    pub round_order_challenges: Vec<E>,
    /// Final claim after the last round.
    pub output_claim: E,
}

/// Drive one sumcheck from a kernel through the canonical round loop.
///
/// The loop performs, per round: kernel message computation, transcript round
/// body exchange, challenge draw, claim advancement, and kernel binding, in
/// exactly the order the legacy drivers established. The observer receives a
/// hook at each step.
///
/// # Errors
///
/// Returns an error when the kernel disagrees with its spec, a round message
/// contradicts the running claim, or any transcript interaction fails.
pub fn run_sumcheck<F, E, C, K>(
    kernel: &mut K,
    channel: &mut C,
    spec: SumcheckSpec,
    invocation: u32,
    observer: &mut dyn SumcheckObserver<E>,
) -> Result<SumcheckOutcome<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckProverChannel<E>,
    K: UnifiedSumcheckKernel<E> + ?Sized,
{
    spec.validate_instance(kernel.num_rounds(), kernel.degree_bound())?;
    let num_rounds = spec.shape().num_rounds();
    let degree_bound = spec.shape().degree_bound();
    let mut claim = kernel.input_claim();
    let claim_site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    channel.bind_input_claim::<F>(claim_site, &claim)?;
    observer.claim_bound(claim)?;

    let mut round_order_challenges = Vec::with_capacity(num_rounds);
    for round in 0..num_rounds {
        observer.round_started(round)?;
        let round_id = u32::try_from(round)
            .map_err(|_| AkitaError::Internal("sumcheck round index does not fit u32".into()))?;
        let message = kernel.round_message(round, claim)?;
        let mut coefficients = match &message {
            RoundMessage::Standard(poly) => {
                if poly.evaluate(E::zero()) + poly.evaluate(E::one()) != claim {
                    return Err(AkitaError::InvalidInput(
                        "sumcheck round polynomial does not match its input claim".into(),
                    ));
                }
                poly.compress().coeffs_except_linear_term().to_vec()
            }
            RoundMessage::EqFactored { inner, .. } => inner.coefficients().to_vec(),
        };
        let coefficient_count = coefficients.len();
        if coefficient_count == 0 && matches!(spec.kind(), SumcheckKind::Standard) {
            return Err(AkitaError::Internal(
                "sumcheck compressed coefficient count is zero".into(),
            ));
        }
        if coefficient_count > degree_bound {
            return Err(match spec.kind() {
                SumcheckKind::Standard => AkitaError::Internal(
                    "sumcheck compressed coefficient count exceeds degree bound".into(),
                ),
                SumcheckKind::EqFactored => AkitaError::Internal(
                    "equality-factored sumcheck coefficient count exceeds the degree bound".into(),
                ),
            });
        }
        coefficients.resize(degree_bound, E::zero());
        let body_site = channel.sumcheck_site(invocation, round_id, SumcheckRole::RoundBody);
        channel.exchange_round_body::<F>(body_site, &mut coefficients)?;
        observer.body_exchanged(round, &coefficients)?;
        let challenge = channel.round_challenge(invocation, round_id)?;
        observer.challenge_bound(round, challenge)?;
        claim = match message {
            RoundMessage::Standard(_) => {
                let compressed = CompressedPoly::new(coefficients);
                compressed.eval_from_hint(&claim, &challenge)
            }
            RoundMessage::EqFactored { tau, .. } => {
                let poly = OmittedConstantPoly::new(coefficients);
                advance_eq_factored_claim(claim, tau, &poly, challenge)
            }
        };
        kernel.bind_challenge(round, challenge)?;
        round_order_challenges.push(challenge);
    }
    kernel.finish()?;
    let point = round_point(&spec, &round_order_challenges);
    observer.finished(&point, claim)?;
    Ok(SumcheckOutcome {
        point,
        round_order_challenges,
        output_claim: claim,
    })
}

/// Drive one verifier-side round replay through the canonical loop.
///
/// # Errors
///
/// Returns an error when the transcript exchange fails, a round body is
/// malformed, or the spec disagrees with the bound equality point.
pub fn replay_sumcheck_rounds<'proof, F, E, C>(
    channel: &mut C,
    spec: SumcheckSpec,
    invocation: u32,
    mut claim: E,
    equality_point: &[E],
) -> Result<SumcheckOutcome<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    let num_rounds = spec.shape().num_rounds();
    let degree_bound = spec.shape().degree_bound();
    match spec.kind() {
        SumcheckKind::EqFactored => {
            spec.shape()
                .validate_instance(equality_point.len(), degree_bound)?;
            if equality_point.is_empty() {
                return Err(AkitaError::InvalidSize {
                    expected: 1,
                    actual: 0,
                });
            }
        }
        SumcheckKind::Standard => {
            spec.shape().validate_instance(num_rounds, degree_bound)?;
            if !equality_point.is_empty() {
                return Err(AkitaError::InvalidInput(
                    "standard sumcheck replay takes no equality point".into(),
                ));
            }
        }
    }
    let claim_site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    public_extensions::<F, E, _>(channel.state_mut(), claim_site, slice::from_ref(&claim))?;

    let mut round_order_challenges = Vec::with_capacity(num_rounds);
    for round in 0..num_rounds {
        let round_id = u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?;
        let body_site = channel.sumcheck_site(invocation, round_id, SumcheckRole::RoundBody);
        let mut coefficients = extension_slots::<E, _>(channel.state_mut(), degree_bound)?;
        exchange_extension_group::<F, E, _>(channel.state_mut(), body_site, &mut coefficients)?;
        let challenge = channel.round_challenge(invocation, round_id)?;
        claim = match spec.kind() {
            SumcheckKind::Standard => {
                let compressed = CompressedPoly::new(coefficients);
                compressed.eval_from_hint(&claim, &challenge)
            }
            SumcheckKind::EqFactored => {
                let tau = match spec.order() {
                    PointOrder::LsbFirst => equality_point
                        .get(round)
                        .copied()
                        .ok_or(AkitaError::InvalidProof)?,
                    PointOrder::MsbFirst => equality_point
                        .get(num_rounds - 1 - round)
                        .copied()
                        .ok_or(AkitaError::InvalidProof)?,
                };
                let poly = OmittedConstantPoly::new(coefficients);
                advance_eq_factored_claim(claim, tau, &poly, challenge)
            }
        };
        round_order_challenges.push(challenge);
    }
    let point = round_point(&spec, &round_order_challenges);
    Ok(SumcheckOutcome {
        point,
        round_order_challenges,
        output_claim: claim,
    })
}

fn round_point<E: Field>(spec: &SumcheckSpec, round_order: &[E]) -> Vec<E> {
    match spec.order() {
        PointOrder::LsbFirst => round_order.to_vec(),
        PointOrder::MsbFirst => round_order.iter().rev().copied().collect(),
    }
}

#[cfg(test)]
mod tests {
    //! Runner behavior is pinned end-to-end by the proof-byte cutover test in
    //! `proof_stream` and by the workspace golden digests. These unit tests
    //! cover the runner-specific surface: point orders, lane adaptation, and
    //! observer sequencing.

    use super::*;
    use crate::traits::{
        EqFactoredSumcheckInstanceProver, SumcheckInstanceProver, SumcheckInstanceVerifier,
    };
    use akita_algebra::poly::multilinear_eval;
    use akita_algebra::split_eq::GruenSplitEq;
    use akita_transcript::{
        ext_challenge, new_prover_channel, new_verifier_channel, ProtocolSiteId, ProverChannel,
        VerifierChannel, SITE_FAMILY_SUMCHECK,
    };
    use jolt_field::{Prime128Offset275 as F, Ring, Zero};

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

        fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<F, AkitaError> {
            let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
            ext_challenge::<F, _>(&mut self.state, site)
        }
    }

    struct TestVerifierChannel<'proof> {
        state: VerifierChannel<'proof>,
        invocation: u32,
    }

    impl<'proof> SumcheckVerifierChannel<'proof, F> for TestVerifierChannel<'proof> {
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

        fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<F, AkitaError> {
            let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
            ext_challenge::<F, _>(&mut self.state, site)
        }
    }

    /// Multilinear table sumcheck that binds the requested coordinate order.
    struct TableInstance {
        evaluations: Vec<F>,
        rounds: usize,
        claim: F,
    }

    impl TableInstance {
        fn new(evaluations: Vec<F>, rounds: usize) -> Self {
            let claim = evaluations.iter().copied().fold(F::zero(), |a, b| a + b);
            Self {
                evaluations,
                rounds,
                claim,
            }
        }
    }

    impl SumcheckInstanceProver<F> for TableInstance {
        fn num_rounds(&self) -> usize {
            self.rounds
        }

        fn degree_bound(&self) -> usize {
            1
        }

        fn input_claim(&self) -> F {
            self.claim
        }

        fn compute_round_univariate(&mut self, _round: usize, _claim: F) -> UnivariatePoly<F> {
            let half = self.evaluations.len() / 2;
            let (zero, one) = (0..half).fold((F::zero(), F::zero()), |(zero, one), index| {
                (
                    zero + self.evaluations[2 * index],
                    one + self.evaluations[2 * index + 1],
                )
            });
            UnivariatePoly::new(vec![zero, one - zero])
        }

        fn ingest_challenge(&mut self, _round: usize, challenge: F) {
            let half = self.evaluations.len() / 2;
            for index in 0..half {
                let zero = self.evaluations[2 * index];
                self.evaluations[index] =
                    zero + challenge * (self.evaluations[2 * index + 1] - zero);
            }
            self.evaluations.truncate(half);
        }
    }

    impl SumcheckInstanceVerifier<F> for TableInstance {
        fn num_rounds(&self) -> usize {
            self.rounds
        }

        fn degree_bound(&self) -> usize {
            1
        }

        fn input_claim(&self) -> F {
            self.claim
        }

        fn expected_output_claim(&self, challenges: &[F]) -> Result<F, AkitaError> {
            multilinear_eval(&self.evaluations, challenges)
        }
    }

    #[test]
    fn lsb_lane_matches_legacy_driver_bytes() {
        let evaluations = (1..=16).map(F::from_u64).collect::<Vec<_>>();
        let mut legacy = TableInstance::new(evaluations.clone(), 4);
        let mut legacy_channel = TestProverChannel {
            state: new_prover_channel(b"runner-lsb"),
            invocation: 7,
        };
        let legacy_outcome = crate::prove_sumcheck(
            &mut crate::InfallibleSumcheck(&mut legacy),
            &mut legacy_channel,
            SumcheckShape::new(4, 1).unwrap(),
            7,
        )
        .unwrap();

        let mut unified = TableInstance::new(evaluations, 4);
        let mut unified_channel = TestProverChannel {
            state: new_prover_channel(b"runner-lsb"),
            invocation: 7,
        };
        let unified_outcome = run_sumcheck::<F, F, _, _>(
            &mut StandardLane(&mut crate::InfallibleSumcheck(&mut unified)),
            &mut unified_channel,
            SumcheckSpec::new(4, 1, SumcheckKind::Standard, PointOrder::LsbFirst).unwrap(),
            7,
            &mut NoObserver,
        )
        .unwrap();
        assert_eq!(legacy_outcome.0, unified_outcome.point);
        assert_eq!(legacy_outcome.1, unified_outcome.output_claim);
        assert_eq!(
            legacy_channel.state.narg_string(),
            unified_channel.state.narg_string()
        );
    }

    #[test]
    fn msb_first_runner_reports_canonical_point() {
        // An MSB-first table kernel: each round folds the top half against
        // the bottom half, binding the most significant coordinate first.
        struct MsbTable {
            evaluations: Vec<F>,
            rounds: usize,
            claim: F,
        }
        impl SumcheckInstanceProver<F> for MsbTable {
            fn num_rounds(&self) -> usize {
                self.rounds
            }
            fn degree_bound(&self) -> usize {
                1
            }
            fn input_claim(&self) -> F {
                self.claim
            }
            fn compute_round_univariate(&mut self, _round: usize, _claim: F) -> UnivariatePoly<F> {
                let half = self.evaluations.len() / 2;
                let zero = self.evaluations[..half]
                    .iter()
                    .fold(F::zero(), |a, &b| a + b);
                let one = self.evaluations[half..]
                    .iter()
                    .fold(F::zero(), |a, &b| a + b);
                UnivariatePoly::new(vec![zero, one - zero])
            }
            fn ingest_challenge(&mut self, _round: usize, challenge: F) {
                let half = self.evaluations.len() / 2;
                for index in 0..half {
                    let zero = self.evaluations[index];
                    self.evaluations[index] =
                        zero + challenge * (self.evaluations[half + index] - zero);
                }
                self.evaluations.truncate(half);
            }
        }
        impl SumcheckInstanceVerifier<F> for MsbTable {
            fn num_rounds(&self) -> usize {
                self.rounds
            }
            fn degree_bound(&self) -> usize {
                1
            }
            fn input_claim(&self) -> F {
                self.claim
            }
            fn expected_output_claim(&self, challenges: &[F]) -> Result<F, AkitaError> {
                multilinear_eval(&self.evaluations, challenges)
            }
        }

        let evaluations = (1..=16).map(F::from_u64).collect::<Vec<_>>();
        let claim = evaluations.iter().fold(F::zero(), |a, &b| a + b);
        let mut kernel = MsbTable {
            evaluations: evaluations.clone(),
            rounds: 4,
            claim,
        };
        let mut channel = TestProverChannel {
            state: new_prover_channel(b"runner-msb"),
            invocation: 3,
        };
        let outcome = run_sumcheck::<F, F, _, _>(
            &mut StandardLane(&mut crate::InfallibleSumcheck(&mut kernel)),
            &mut channel,
            SumcheckSpec::new(4, 1, SumcheckKind::Standard, PointOrder::MsbFirst).unwrap(),
            3,
            &mut NoObserver,
        )
        .unwrap();
        // The canonical point reproduces the verifier's multilinear
        // evaluation over the same table, even though the prover bound the
        // most significant coordinate first.
        let expected = multilinear_eval(&evaluations, &outcome.point).unwrap();
        assert_eq!(expected, outcome.output_claim);
        assert_eq!(
            outcome.point,
            outcome
                .round_order_challenges
                .iter()
                .rev()
                .copied()
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn observer_sees_every_transcript_step_in_order() {
        #[derive(Default)]
        struct Recorder {
            events: Vec<String>,
        }
        impl SumcheckObserver<F> for Recorder {
            fn claim_bound(&mut self, _claim: F) -> Result<(), AkitaError> {
                self.events.push("claim".into());
                Ok(())
            }
            fn round_started(&mut self, round: usize) -> Result<(), AkitaError> {
                self.events.push(format!("start{round}"));
                Ok(())
            }
            fn body_exchanged(
                &mut self,
                round: usize,
                coefficients: &[F],
            ) -> Result<(), AkitaError> {
                self.events
                    .push(format!("body{round}x{}", coefficients.len()));
                Ok(())
            }
            fn challenge_bound(&mut self, round: usize, _challenge: F) -> Result<(), AkitaError> {
                self.events.push(format!("challenge{round}"));
                Ok(())
            }
            fn finished(&mut self, point: &[F], _output_claim: F) -> Result<(), AkitaError> {
                self.events.push(format!("finish{}", point.len()));
                Ok(())
            }
        }

        let evaluations = (1..=8).map(F::from_u64).collect::<Vec<_>>();
        let mut kernel = TableInstance::new(evaluations, 3);
        let mut channel = TestProverChannel {
            state: new_prover_channel(b"runner-observer"),
            invocation: 1,
        };
        let mut recorder = Recorder::default();
        run_sumcheck::<F, F, _, _>(
            &mut StandardLane(&mut crate::InfallibleSumcheck(&mut kernel)),
            &mut channel,
            SumcheckSpec::new(3, 1, SumcheckKind::Standard, PointOrder::LsbFirst).unwrap(),
            1,
            &mut recorder,
        )
        .unwrap();
        assert_eq!(
            recorder.events,
            vec![
                "claim",
                "start0",
                "body0x1",
                "challenge0",
                "start1",
                "body1x1",
                "challenge1",
                "start2",
                "body2x1",
                "challenge2",
                "finish3",
            ]
        );
    }

    #[test]
    fn eq_factored_lane_replays_against_replay_rounds() {
        // Two-round equality-factored instance from the proof-stream tests,
        // driven through the lane and replayed by the unified verifier loop.
        struct TwoRoundEq {
            equality: [F; 2],
            split: GruenSplitEq<F>,
            coefficients: [F; 4],
            first_challenge: Option<F>,
        }
        impl EqFactoredSumcheckInstanceProver<F> for TwoRoundEq {
            fn num_rounds(&self) -> usize {
                2
            }
            fn degree_bound(&self) -> usize {
                1
            }
            fn input_claim(&self) -> F {
                let [a, b, c, d] = self.coefficients;
                let [x, y] = self.equality;
                a + b * x + c * y + d * x * y
            }
            fn current_tau(&self) -> F {
                self.split.current_tau()
            }
            fn compute_round_eq_factored(
                &mut self,
                round: usize,
                _claim: F,
            ) -> OmittedConstantPoly<F> {
                let [a, b, c, d] = self.coefficients;
                let coefficients = if round == 0 {
                    vec![a + c * self.equality[1], b + d * self.equality[1]]
                } else {
                    let first = self.first_challenge.unwrap();
                    vec![a + b * first, c + d * first]
                };
                OmittedConstantPoly::from_q_coefficients(coefficients)
            }
            fn ingest_challenge(&mut self, round: usize, challenge: F) {
                if round == 0 {
                    self.first_challenge = Some(challenge);
                }
                self.split.bind(challenge);
            }
        }

        let equality = [F::from_u64(2), F::from_u64(5)];
        let coefficients = [
            F::from_u64(3),
            F::from_u64(7),
            F::from_u64(11),
            F::from_u64(13),
        ];
        let mut kernel = TwoRoundEq {
            equality,
            split: GruenSplitEq::new(&equality).unwrap(),
            coefficients,
            first_challenge: None,
        };
        let claim = EqFactoredSumcheckInstanceProver::input_claim(&kernel);
        let mut prover = TestProverChannel {
            state: new_prover_channel(b"runner-eq"),
            invocation: 5,
        };
        let spec = SumcheckSpec::new(2, 1, SumcheckKind::EqFactored, PointOrder::LsbFirst).unwrap();
        let outcome = run_sumcheck::<F, F, _, _>(
            &mut EqFactoredLane(&mut crate::InfallibleEqFactoredSumcheck(&mut kernel)),
            &mut prover,
            spec,
            5,
            &mut NoObserver,
        )
        .unwrap();
        let proof = prover.state.narg_string().to_vec();

        let mut verifier = TestVerifierChannel {
            state: new_verifier_channel(b"runner-eq", &proof),
            invocation: 5,
        };
        let replay =
            replay_sumcheck_rounds::<F, F, _>(&mut verifier, spec, 5, claim, &equality).unwrap();
        assert_eq!(replay.output_claim, outcome.output_claim);
        assert_eq!(replay.point, outcome.point);
        assert!(verifier.state.check_eof().is_ok());
    }
}
