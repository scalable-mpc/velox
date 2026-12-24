use planner::api::engine::Application;
use fields::{LargeFieldSer, ProtocolField};

use crate::{Context, msg::ProtMsg, protocol::tuple_verification::ex_compr_state::ExComprState};

use super::{deser_statistical, open_statistical_sharings, pop_statistical_sharing, ser_statistical};

impl<F: ProtocolField, A: Application<F>> Context<F, A>{
    /// Open a uniformly random coin in the statistical extension `K`: one
    /// random sharing over `F` per coefficient, sent together.
    pub async fn toss_common_coin(&mut self, depth: usize){
        let Some(coin_share) = pop_statistical_sharing(&mut self.rand_sharings_state.rand_sharings_coin) else {
            log::warn!("toss_common_coin: No coins left to toss at depth {}. Cannot proceed.", depth);
            return;
        };
        let prot_msg = ProtMsg::ReconstructCoin(ser_statistical::<F>(&coin_share), depth);

        self.broadcast(prot_msg).await;
        if depth == self.delinearization_depth{
            self.verify_coin_toss_deserialization().await;
        }
        else {
            self.verify_level_termination(depth).await;
        }
    }

    /// Collect the coin shares of `depth` and open the coin from the first
    /// `2t + 1`, one for each sender, with a degree-`t` check. At least
    /// `t + 1` of these shares are honest and fix the polynomial, so a wrong
    /// share cannot change the coin: it fails the check, and the protocol
    /// stops. Without the check, `t` corrupt parties that see an honest share
    /// first could set the coin to a value that they chose in advance.
    pub async fn handle_common_coin_msg(&mut self, lf_share: LargeFieldSer, sender: usize, depth: usize){
        let Some(share) = deser_statistical::<F>(&lf_share) else {
            log::warn!("Undecodable coin share from sender {} at depth {}", sender, depth);
            return;
        };
        let evaluation_point = Self::get_share_evaluation_point(sender, self.use_fft, self.roots_of_unity.clone());
        let ex_compr_state = self.verf_state.ex_compr_state.entry(depth).or_insert_with(|| ExComprState::new(depth));
        if ex_compr_state.is_coin_opened || ex_compr_state.coin_toss_shares.0.contains(&evaluation_point){
            return;
        }
        ex_compr_state.coin_toss_shares.0.push(evaluation_point);
        ex_compr_state.coin_toss_shares.1.push(share);
        log::info!("Received coin toss from sender {} at depth {}", sender, depth);

        if ex_compr_state.coin_toss_shares.0.len() < 2 * self.num_faults + 1{
            return;
        }
        ex_compr_state.is_coin_opened = true;
        let (points, shares) = std::mem::take(&mut ex_compr_state.coin_toss_shares);
        let Some(mut opened) = open_statistical_sharings::<F>(points, &[shares], self.num_faults) else {
            log::error!("Common coin at depth {}: the shares do not lie on a degree-t polynomial; abandoning the protocol", depth);
            return;
        };
        ex_compr_state.coin_output = opened.pop();
        log::info!("Reconstructed common coin at depth {}: {:?}", depth, ex_compr_state.coin_output);
        if depth == self.delinearization_depth{
            self.verify_coin_toss_deserialization().await;
        }
        else{
            self.verify_level_termination(depth).await;
        }
    }
}
