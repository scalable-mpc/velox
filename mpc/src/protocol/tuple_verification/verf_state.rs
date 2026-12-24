use std::collections::HashMap;

use super::{ex_compr_state::ExComprState, StatisticalElement};
use lambdaworks_math::field::element::FieldElement;
use fields::ProtocolField;

/// The multiplication tuples of one depth: for each gate `k`, the operand
/// vectors `x_k`, `y_k` and the sharing `z_k` the protocol gave for their
/// inner product. A plain multiplication is an inner product of length 1.
pub struct DepthTuples<F: ProtocolField>{
    /// Operand length of every gate at this depth. `0` until the operands
    /// of the depth arrive: the products can be recorded first.
    pub gate_len: usize,
    /// The `x` operands, `gate_len` terms for each gate, gate after gate.
    pub x: Vec<FieldElement<F>>,
    /// The `y` operands, in the same layout as `x`.
    pub y: Vec<FieldElement<F>>,
    /// One product sharing for each gate.
    pub z: Vec<FieldElement<F>>,
}

impl<F: ProtocolField> DepthTuples<F>{
    /// A depth with nothing recorded yet.
    fn empty() -> Self{
        Self{ gate_len: 0, x: Vec::new(), y: Vec::new(), z: Vec::new() }
    }

    /// True if `x` and `y` hold exactly `gate_len` terms for each product in
    /// `z`. A depth that got operands of two lengths cannot satisfy this:
    /// with `g` the recorded length, `n_1` gates of length `g` and `n_2` of
    /// length `g' ≠ g` give `n_1·g + n_2·g' ≠ (n_1 + n_2)·g` terms.
    pub fn is_consistent(&self) -> bool{
        self.gate_len > 0 && self.x.len() == self.y.len() && self.x.len() == self.z.len() * self.gate_len
    }
}

pub struct VerificationState<F: ProtocolField>{
    /// The multiplication tuples to verify, by engine depth.
    pub mult_tuples: HashMap<usize, DepthTuples<F>>,
    pub ex_compr_state: HashMap<usize, ExComprState<F>>,
    // Prepare a beaver triple as a random mask for verification, over `K`
    pub random_mask: (Option<StatisticalElement<F>>,Option<StatisticalElement<F>>,Option<StatisticalElement<F>>),
    // indices, x_shares, y_shares, z_shares; the shares are over `K`
    pub output_verf_reconstruction_shares: (Vec<FieldElement<F>>, Vec<StatisticalElement<F>>, Vec<StatisticalElement<F>>, Vec<StatisticalElement<F>>),

    /// Set once this party's own circuit has finished and `delinearize_mult_tuples`
    /// has drawn the verification mask. Until then `mult_tuples` is still being
    /// filled, and delinearizing it would fold a partial tuple sequence.
    pub delinearization_ready: bool,
    /// Set once the tuple sequence has actually been delinearized, so the step
    /// runs exactly once.
    pub delinearized: bool,

    /// Every value an application revealed, by engine depth: the sharings
    /// that were opened and the public values that came back. The
    /// verification phase checks a coin-weighted combination of
    /// `[v_i] − v_i` before the output is unmasked.
    pub revealed: HashMap<usize, (Vec<FieldElement<F>>, Vec<FieldElement<F>>)>,
    /// Set once this party has folded its own reveals into `[Δ]` and broadcast
    /// its share; until then shares from faster parties are only collected.
    pub reveal_check_sent: bool,
    /// Set once `[Δ]` has been opened, so the check runs exactly once.
    pub reveal_check_done: bool,
    /// The shares of `[Δ]` received so far: evaluation points and shares
    /// over `K`.
    pub reveal_check_shares: (Vec<FieldElement<F>>, Vec<StatisticalElement<F>>),

    /// The two halves of verification run side by side; the output waits
    /// for both. `verification_finished` makes the handover run once.
    pub tuples_verified: bool,
    pub reveals_verified: bool,
    pub verification_finished: bool,
}

impl<F: ProtocolField> VerificationState<F>{
    pub fn new() -> Self {
        VerificationState{
            mult_tuples: HashMap::new(),
            ex_compr_state: HashMap::new(),
            random_mask: (None, None, None),
            output_verf_reconstruction_shares: (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            delinearization_ready: false,
            delinearized: false,
            revealed: HashMap::new(),
            reveal_check_sent: false,
            reveal_check_done: false,
            reveal_check_shares: (Vec::new(), Vec::new()),
            tuples_verified: false,
            reveals_verified: false,
            verification_finished: false,
        }
    }

    /// Move every verified depth's tuples out of `mult_tuples`, in ascending
    /// depth order so all parties delinearize the same sequence.
    ///
    /// Takes rather than clones, and drops the map afterwards: delinearization is
    /// the only reader of `mult_tuples` (see `verify_coin_toss_deserialization`),
    /// it runs once, and nothing writes to the map after it — `add_mult_inputs`
    /// and `add_mult_output_shares` are both gated on `is_verified_depth`, and no
    /// verified depth is still running by the time this is called.
    pub fn take_verified_tuples(&mut self, is_verified: impl Fn(usize) -> bool) -> Vec<DepthTuples<F>>{
        let mut verified: Vec<(usize, DepthTuples<F>)> = self.mult_tuples.drain()
            .filter(|(depth, _)| is_verified(*depth))
            .collect();
        verified.sort_by_key(|(depth, _)| *depth);
        verified.into_iter().map(|(_, tuples)| tuples).collect()
    }

    /// Record the operands of the gates at `depth`, `gate_len` terms for each
    /// gate, gate after gate. A depth records its operands once; its products
    /// come through [`add_mult_output_shares`](Self::add_mult_output_shares),
    /// before or after the operands. The first operands set the gate length.
    pub fn add_mult_inputs(&mut self, depth: usize, gate_len: usize, x: Vec<FieldElement<F>>, y: Vec<FieldElement<F>>) {
        let entry = self.mult_tuples.entry(depth).or_insert_with(DepthTuples::empty);
        if entry.gate_len == 0 {
            entry.gate_len = gate_len;
        }
        entry.x.extend(x);
        entry.y.extend(y);
    }

    /// Record the operand vectors of the gates at `depth`. Every vector must
    /// have the length of the first one; the multiplication paths check this
    /// before they get here, and a depth that broke it fails
    /// [`DepthTuples::is_consistent`] or the tuple check.
    pub fn add_inner_product_inputs(&mut self, depth: usize, x: &[Vec<FieldElement<F>>], y: &[Vec<FieldElement<F>>]) {
        let gate_len = x.first().map_or(1, Vec::len);
        let flatten = |vectors: &[Vec<FieldElement<F>>]| vectors.iter().flatten().cloned().collect();
        self.add_mult_inputs(depth, gate_len, flatten(x), flatten(y));
    }

    /// Record the product sharing of each gate at `depth`, in gate order.
    pub fn add_mult_output_shares(&mut self, depth: usize, output_shares: Vec<FieldElement<F>>) {
        let entry = self.mult_tuples.entry(depth).or_insert_with(DepthTuples::empty);
        entry.z.extend(output_shares);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fields::Mersenne31Field;

    type F = Mersenne31Field;

    fn elems(n: usize) -> Vec<FieldElement<F>> {
        (0..n as u64).map(FieldElement::<F>::from).collect()
    }

    /// The products of a depth can be recorded before its operands; the
    /// operands still set the gate length.
    #[test]
    fn products_before_operands_keep_the_operand_length() {
        let mut state = VerificationState::<F>::new();
        state.add_mult_output_shares(7, elems(2));
        state.add_mult_inputs(7, 3, elems(6), elems(6));
        state.add_mult_inputs(8, 1, elems(2), elems(2));
        state.add_mult_output_shares(8, elems(2));
        let depths = state.take_verified_tuples(|_| true);
        assert_eq!(depths.iter().map(|tuples| tuples.gate_len).collect::<Vec<_>>(), vec![3, 1]);
        assert!(depths.iter().all(DepthTuples::is_consistent));
    }

    /// A depth with products and no operands is not consistent.
    #[test]
    fn products_without_operands_are_not_consistent() {
        let mut state = VerificationState::<F>::new();
        state.add_mult_output_shares(7, elems(2));
        assert!(!state.take_verified_tuples(|_| true)[0].is_consistent());
    }
}
