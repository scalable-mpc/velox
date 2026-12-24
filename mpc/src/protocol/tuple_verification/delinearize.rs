use planner::api::engine::Application;

use crate::{Context, protocol::online_phase::APPLICATION_DEPTH_OFFSET};
use fields::ProtocolField;

use super::{StatisticalElement, pop_statistical_sharing, verf_state::DepthTuples};

impl<F: ProtocolField, A: Application<F>> Context<F, A>{
    // This function will be used to compress the multiplication tuples
    // It will take the shares of a, b, and the output and compress them into a single representation
    pub async fn delinearize_mult_tuples(&mut self){
        // Here we will implement the logic for compressing the multiplication tuples
        // This might involve some form of serialization or aggregation of the shares
        // Initiate the random mask generation for the last level
        log::info!("Initiating verification process: Preparing a random mask and tossing a common coin");
        // The mask lives in `K` with the rest of the compression: `d` random
        // sharings over `F` for each half.
        let random_a_share = pop_statistical_sharing(&mut self.rand_sharings_state.rand_sharings_mult).unwrap();
        let random_b_share = pop_statistical_sharing(&mut self.rand_sharings_state.rand_sharings_mult).unwrap();

        //let vec_a_share = vec![vec![random_a_share]];
        //let vec_b_share = vec![vec![random_b_share]];

        self.verf_state.random_mask.0 = Some(random_a_share);
        self.verf_state.random_mask.1 = Some(random_b_share);
        // Only now is this party's tuple sequence complete. `handle_common_coin_msg`
        // can reconstruct the delinearization coin well before we get here - the
        // coin shares come from parties that have already finished their circuit -
        // and without this flag it would delinearize whatever subset of depths had
        // been recorded so far.
        self.verf_state.delinearization_ready = true;

        //self.choose_multiplication_protocol(vec_a_share, vec_b_share, self.delinearization_depth).await;
        self.toss_common_coin(self.delinearization_depth).await;
    }

    pub async fn verify_coin_toss_deserialization(&mut self){
        // Both guards are load-bearing: this is reached from `toss_common_coin`
        // and again from `handle_common_coin_msg`, in either order.
        if !self.verf_state.delinearization_ready || self.verf_state.delinearized{
            return;
        }
        if !self.verf_state.ex_compr_state.contains_key(&self.delinearization_depth){
            return;
        }
        let ex_compr_state = self.verf_state.ex_compr_state.get_mut(&self.delinearization_depth).unwrap();
        if ex_compr_state.coin_output.is_none(){
            return;
        }
        let coin_value = ex_compr_state.coin_output.clone().unwrap();
        let _depth_factor = self.compression_factor;
        // Reduce multiplicative depth by a factor of k in each iteration
        // Collect all multiplication tuples so far.
        //
        // Every depth the circuit and the random bit preparation multiplied at,
        // in a fixed order so all parties delinearize the same tuple sequence.
        // Verification's own multiplications live at `delinearization_depth` and
        // above, and are not themselves verified.
        //
        // The tuples are moved out, not copied: this is their last reader, so
        // holding a second copy of every (a, b, a*b) in the circuit alongside
        // `verf_state.mult_tuples` doubled the largest long-lived allocation in
        // the engine for the whole of verification.
        self.verf_state.delinearized = true;
        // The reveal check needs only the coin and this party's finished
        // circuit, both in hand here: start it now, alongside the compression.
        self.init_reveal_check().await;
        let is_verified_depth = |depth: usize| {
            depth == self.preprocessing_mult_depth
                || (depth >= APPLICATION_DEPTH_OFFSET && depth < self.delinearization_depth)
        };
        let depths = self.verf_state.take_verified_tuples(is_verified_depth);
        let num_gates: usize = depths.iter().map(|tuples| tuples.z.len()).sum();
        let Some((weighted_x, y_values, summed_mult_value)) = fold_tuples(depths, &coin_value) else {
            log::error!("Invalid multiplication tuples for delinearization ({} gates), abandoning process", num_gates);
            return;
        };
        log::info!("{} multiplication gates folded into {} terms over a degree-{} extension",
            num_gates, weighted_x.len(), F::STATISTICAL_DEGREE);
        // Compress shares with dimension reduction factor k
        self.init_compression_level(weighted_x, y_values, summed_mult_value, self.delinearization_depth +2).await;
    }
}

/// Fold the tuples of every depth into one inner-product claim over `K`,
/// `Σ weighted_x · y = z`, with the coin `r`. Gate `k` (counted over all
/// depths) gets the weight `r^k` on every term of its inner product, so the
/// claim is
///
/// ```text
/// Σ_k r^k · Σ_j x_kj · y_kj = Σ_k r^k · z_k.
/// ```
///
/// If any gate has `z_k ≠ x_k · y_k`, the difference of the two sides is a
/// nonzero polynomial in `r` of degree below the number of gates, so a wrong
/// tuple survives the fold with probability below `#gates / |K|`. `None` when
/// there are no terms or a depth is not consistent.
fn fold_tuples<F: ProtocolField>(
    depths: Vec<DepthTuples<F>>,
    coin: &StatisticalElement<F>,
) -> Option<(Vec<StatisticalElement<F>>, Vec<StatisticalElement<F>>, StatisticalElement<F>)> {
    let num_terms: usize = depths.iter().map(|tuples| tuples.x.len()).sum();
    if num_terms == 0 || !depths.iter().all(DepthTuples::is_consistent) {
        return None;
    }
    let embed = |value: &_| F::from_statistical_coeffs(std::slice::from_ref(value));
    let mut weight = StatisticalElement::<F>::one();
    let mut weighted_x = Vec::with_capacity(num_terms);
    let mut y = Vec::with_capacity(num_terms);
    let mut z = StatisticalElement::<F>::zero();
    for tuples in depths {
        for (x_gate, z_gate) in tuples.x.chunks(tuples.gate_len).zip(tuples.z.iter()) {
            weighted_x.extend(x_gate.iter().map(|x| embed(x) * &weight));
            z += embed(z_gate) * &weight;
            weight *= coin;
        }
        y.extend(tuples.y.iter().map(embed));
    }
    Some((weighted_x, y, z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fields::Mersenne31Field;
    use lambdaworks_math::field::element::FieldElement;

    type F = Mersenne31Field;
    type E = FieldElement<F>;

    fn rand_vec(len: usize) -> Vec<E> {
        (0..len).map(|_| F::rand()).collect()
    }

    /// A depth of `gates` inner products of length `gate_len`, with correct
    /// products.
    fn depth(gates: usize, gate_len: usize) -> DepthTuples<F> {
        let (x, y) = (rand_vec(gates * gate_len), rand_vec(gates * gate_len));
        let z = x.chunks(gate_len).zip(y.chunks(gate_len))
            .map(|(a, b)| a.iter().zip(b).map(|(u, v)| u * v).sum())
            .collect();
        DepthTuples { gate_len, x, y, z }
    }

    /// True if the folded claim holds: the inner product of the folded
    /// vectors equals the folded product.
    fn claim_holds(depths: Vec<DepthTuples<F>>) -> bool {
        let coin = F::from_statistical_coeffs(&[F::rand(), F::rand()]);
        let (x, y, z) = fold_tuples(depths, &coin).expect("consistent tuples");
        x.iter().zip(&y).map(|(a, b)| a * b).sum::<StatisticalElement<F>>() == z
    }

    #[test]
    fn correct_scalar_and_inner_product_tuples_pass() {
        assert!(claim_holds(vec![depth(5, 1), depth(3, 7), depth(4, 1)]));
    }

    #[test]
    fn a_wrong_product_fails() {
        let mut depths = vec![depth(5, 1), depth(3, 7)];
        depths[1].z[2] += E::one();
        assert!(!claim_holds(depths));
    }

    /// Only the first term was recorded before inner products had a gate
    /// length; a change in a later term must now fail.
    #[test]
    fn a_wrong_term_after_the_first_fails() {
        let mut depths = vec![depth(3, 7)];
        depths[0].x[2 * 7 + 6] += E::one();
        assert!(!claim_holds(depths));
    }

    #[test]
    fn mixed_lengths_in_one_depth_are_refused() {
        let mut tuples = depth(2, 3);
        tuples.x.push(F::rand());
        tuples.y.push(F::rand());
        tuples.z.push(F::rand());
        let coin = F::from_statistical_coeffs(&[F::rand(), F::rand()]);
        assert!(fold_tuples(vec![tuples], &coin).is_none());
        assert!(fold_tuples::<F>(Vec::new(), &coin).is_none());
    }
}
