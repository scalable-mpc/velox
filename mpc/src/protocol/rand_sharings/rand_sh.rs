use planner::api::engine::Application;
use std::{collections::{HashMap, HashSet}, ops::{Add, Mul}};

use fields::{LargeFieldSer, rand_field_element, rayon_async, ProtocolField, FieldSer};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use types::{ProtSyncMsg, Replica, SyncMsg, SyncState};
use crate::{context::Context, protocol::rand_sharings::ApplicationPreprocessing};
use lambdaworks_math::field::element::FieldElement;

/// ACSS batch carrying the `r` values that get squared into random bits.
pub const RAND_BIT_ACSS_BATCH: usize = 0;
/// ACSS batch carrying the masks consumed by multiplication gates, coins and
/// verification.
pub const MULT_ACSS_BATCH: usize = 1;
/// Number of ACSS batches each party deals during preprocessing.
pub const NUM_ACSS_BATCHES: usize = 2;

/// Sh2t batch carrying the 2t-sharings of zero.
pub const ZERO_SH2T_BATCH: usize = 0;
/// Number of Sh2t batches each party deals during preprocessing.
pub const NUM_SH2T_BATCHES: usize = 1;

impl<F: ProtocolField, A: Application<F>> Context<F, A>{
    pub async fn init_rand_sh(&mut self){
        // How much preprocessing the circuit needs is the application's call,
        // read once at construction (see `Context::spawn`): everything
        // downstream — the ACSS/Sh2t batch sizes here, the handover in
        // `hand_preprocessing_to_application` — works off the same answer.
        let counts = self.preprocessing_counts.clone();
        // Number of random wires the circuit requires.
        let wires = self.random_wires.clone();
        let num_mult_gates = counts.mult_gates();
        let num_rand_bits = wires.bits;
        let num_wire_sharings = wires.sharings;
        let num_depths = counts.depth();
        let num_outputs = counts.output;

        let t = self.num_faults;

        // Reserve each circuit depth a fixed slice of the pool, computed from the
        // application's per-depth gate profile. Every party derives the same
        // table, so depth `d` binds to the same masks everywhere regardless of
        // the order the depths are scheduled locally.
        self.app_preprocessing = ApplicationPreprocessing::plan(&counts, t);
        let app_rand_total = self.app_preprocessing.rand_total();
        let app_zero_total = self.app_preprocessing.zero_total();
        // Combining the ACS-agreed dealers' contributions through the Vandermonde
        // matrix turns each raw value a party deals into `t+1` random sharings.
        let sharings_per_value = t + 1;
        let batch_size_for = |sharings: usize| sharings.div_ceil(sharings_per_value);

        let group = 2*t + 1;
        // `init_linear_multiplication_prot` pads every batch it is handed up to a
        // multiple of 2t+1, and the padding consumes masks like real gates do.
        // The circuit's own padding is already counted exactly in
        // `app_rand_total`, depth by depth; this covers the one other batch that
        // draws from the pool outside verification, the random bit squaring.
        let rand_bit_squaring_padding = 2 * group;
        let compression_factor = self.compression_factor.max(2);

        // Random sharings, by consumer:
        //  - one mask per multiplication gate,
        //  - two per random bit — the `r` that gets squared (dealt in batch 0)
        //    and the mask for that squaring multiplication (batch 1),
        //  - one per random wire sharing the application reads directly,
        //  - the coin sharings and the verification multiplications.
        //
        // A random bit is lost when its `r` is zero (probability `1/p`), so
        // the engine makes `bits_to_make` and hands over `num_rand_bits`. With
        // `N` bits and `p` the modulus, the number of zeros is about
        // Poisson(λ = N/p), and P(X ≥ k) ≤ (eλ/k)^k ≤ 2^-k when k ≥ 2eλ. The
        // surplus `40 + 6N/p` is at least that, so a shortfall has
        // probability below 2^-40. An application that asks for no bits
        // gets no surplus.
        let zero_square_surplus = if num_rand_bits == 0 {
            0
        } else {
            40 + F::PRIME_MODULUS.map_or(0, |p| (6 * num_rand_bits as u128).div_ceil(p) as usize)
        };
        let bits_to_make = num_rand_bits + zero_square_surplus;
        self.rand_bit_batch_size = batch_size_for(bits_to_make + group);

        // Verification multiplies its own tuples, and those multiplications draw
        // from the same pool. It compresses every term of every tuple the
        // circuit and the random bit squaring produced — including the surplus
        // bits the batch rounding above creates, which are squared and verified
        // like the rest. An inner-product gate gives one term for each element
        // of its vectors.
        let num_tuples = self.rand_bit_batch_size * (t + 1) + counts.verified_terms();
        // Each compression level divides the term count by `compression_factor`,
        // until a single term is left.
        let mut compression_levels = 1;
        let mut remaining_tuples = num_tuples;
        while remaining_tuples > 1 {
            remaining_tuples = remaining_tuples.div_ceil(compression_factor);
            compression_levels += 1;
        }
        // Each of the verification gates is an inner product over the statistical
        // extension, which runs as `d` inner products over `F`.
        // The linear protocol charges whole groups of `2t+1` gates, at `2t+1`
        // random and `t+1` zero sharings per group.
        let d = F::STATISTICAL_DEGREE;
        let verification_groups =
            compression_levels * 2 * (d * (compression_factor + 1)).div_ceil(group);
        // Plus the random beaver mask `delinearize_mult_tuples` pops: two
        // sharings over the extension, `d` over `F` each.
        let verification_rand = verification_groups * group + 2 * d;

        self.mult_batch_size = batch_size_for(
            app_rand_total
            + num_wire_sharings
            + bits_to_make
            + rand_bit_squaring_padding
            + verification_rand
            + self.total_sharings_for_coins
        );
        // Zero sharings: the linear protocol draws `t+1` of them for every group
        // of 2t+1 multiplication gates — more than half a sharing per gate, so budgeting half
        // underfeeds it and the protocol aborts partway through.
        //
        // Every batch rounds up to whole groups on its own, and a depth holding
        // fewer than 2t+1 gates still burns a full group. Budget per consumer so
        // that waste is counted once per batch rather than once overall: the
        // rand-bit squaring is one batch, each circuit depth is one, and
        // verification's batches are already counted in groups above.
        // The circuit's zero sharings are counted exactly by the reservation
        // table; the rand-bit squaring and verification are budgeted in groups.
        let zero_sharing_groups =
            (bits_to_make + group).div_ceil(group)
            + verification_groups;
        self.zero_batch_size = batch_size_for(app_zero_total + zero_sharing_groups * (t + 1));
        // AVSS masks blind the output wires before public reconstruction.
        self.output_mask_size = batch_size_for(num_outputs) + 1;

        log::info!(
            "Preprocessing sized from the application: {} multiplication gates, {} random bits, \
             {} random wire sharings, {} output wires over {} depths -> ACSS batches of {} (rand bit) \
             and {} (mult) values, {} zero values, {} output masks per party; verification budgeted \
             {} random and {} zero sharings for {} tuples over {} compression levels",
            num_mult_gates, num_rand_bits, num_wire_sharings, num_outputs, num_depths,
            self.rand_bit_batch_size, self.mult_batch_size, self.zero_batch_size, self.output_mask_size,
            verification_rand, verification_groups * (t + 1), num_tuples, compression_levels
        );
        log::info!(
            "Circuit depths reserved {} masks and {} zero sharings across {} depths, laid out by depth",
            app_rand_total, app_zero_total, num_depths
        );

        // Prepare the ACSS secret batches. The vector index doubles as the ACSS
        // instance id, so the order here has to match `RAND_BIT_ACSS_BATCH` /
        // `MULT_ACSS_BATCH`.
        let acss_batch_sizes = [
            (RAND_BIT_ACSS_BATCH, self.rand_bit_batch_size),
            (MULT_ACSS_BATCH, self.mult_batch_size),
        ];
        for (index, batch_size) in acss_batch_sizes.iter(){
            log::info!("Preparing secret sharing batch {} with {} values", index, batch_size);
        }
        let deg_t_batches: Vec<Vec<LargeFieldSer>> = rayon_async(move || {
            acss_batch_sizes.into_iter()
                .map(|(_index, batch_size)|{
                    (0..batch_size).into_par_iter()
                        .map(|_| rand_field_element::<F>().ser_be())
                        .collect()
                })
                .collect()
        }).await;

        // Hold all prepared ACSS secret batches in memory and deal only the first one.
        // Subsequent batches are dealt one at a time as senders complete the in-flight
        // batch (see `dispatch_next_acss_batch` / `handle_acss_term_msg`).
        self.rand_sharings_state.acss_pending = deg_t_batches;
        self.rand_sharings_state.acss_dispatch_cursor = 0;
        self.dispatch_next_acss_batch().await;

        // Initiate input sharing module as well. The application decides what
        // this party contributes to the circuit's input wires.
        self.initialize_input_sharing().await;

        log::info!("Preparing 2t sharing in preprocessing phase with {} values", self.zero_batch_size);
        let zero_batch_size = self.zero_batch_size;
        let zeros: Vec<Vec<LargeFieldSer>> = rayon_async(move || {
            vec![
                (0..zero_batch_size).into_par_iter()
                    .map(|_| FieldElement::<F>::zero().ser_be())
                    .collect()
            ]
        }).await;

        // Likewise, hold all prepared Sh2t (zero) batches and deal only the first one;
        // the rest are paced as senders complete the in-flight batch.
        self.rand_sharings_state.sh2t_pending = zeros;
        self.rand_sharings_state.sh2t_dispatch_cursor = 0;
        self.dispatch_next_sh2t_batch().await;

        // Random masks for output wires
        let mut random_masks = Vec::new();
        for _ in 0..self.output_mask_size{
            random_masks.push(rand_field_element::<F>().ser_be());
        }
        let avss_status = self.avss_send.send((true, Some(random_masks), None)).await;
        if avss_status.is_err(){
            log::error!("Failed to send random values to AVSS protocol {:?}", avss_status.err().unwrap());
        }
    }

    /// Deal the next pending ACSS secret batch, if any remain. The vector index is
    /// used as the instance id, and the secret is moved out (freeing it from the
    /// pending buffer) as it is dealt.
    pub async fn dispatch_next_acss_batch(&mut self){
        let cur = self.rand_sharings_state.acss_dispatch_cursor;
        if cur >= self.rand_sharings_state.acss_pending.len(){
            return;
        }
        let batch = std::mem::take(&mut self.rand_sharings_state.acss_pending[cur]);
        self.rand_sharings_state.acss_dispatch_cursor += 1;
        log::info!("Initiating secret sharing in preprocessing phase for batch {}", cur);
        let status = self.acss_ab_send.send((cur, batch)).await;
        if status.is_err(){
            log::error!("Failed to send random values to ACSS protocol for batch {} because of error: {:?}", cur, status.err().unwrap());
        }
    }

    /// Deal the next pending Sh2t (zero) batch, if any remain. Mirrors
    /// `dispatch_next_acss_batch` for the Sh2t module.
    pub async fn dispatch_next_sh2t_batch(&mut self){
        let cur = self.rand_sharings_state.sh2t_dispatch_cursor;
        if cur >= self.rand_sharings_state.sh2t_pending.len(){
            return;
        }
        let batch = std::mem::take(&mut self.rand_sharings_state.sh2t_pending[cur]);
        self.rand_sharings_state.sh2t_dispatch_cursor += 1;
        log::info!("Initiating 2t sharing in preprocessing phase for batch {}", cur);
        let status = self.sh2t_send.send((cur, batch)).await;
        if status.is_err(){
            log::error!("Failed to send random values to Sh2t protocol for batch {} because of error: {:?}", cur, status.err().unwrap());
        }
    }

    pub async fn handle_acss_term_msg(&mut self, instance: usize, sender: usize, shares: Option<Vec<LargeFieldSer>>){
        log::info!("Received ACSS shares from sender {} for batch {}", sender, instance);
        if shares.is_none(){
            log::error!("Abort ACSS protocol of dealer {} and terminate MPC", sender);
            return;
        }
        
        if self.rand_sharings_state.rand_sharings_mult.len() > 0{
            log::info!("Finished processing random sharings, ignoring ACSS and SH2t for all subsequent batches and senders: sender {}", sender);
            return;
        }

        let shares_deser: Vec<FieldElement<F>> = deserialize_shares_async(shares.unwrap()).await;

        if !self.rand_sharings_state.shares.contains_key(&sender){
            self.rand_sharings_state.shares.insert(sender, HashMap::default());
        }

        let shares_batches_map = self.rand_sharings_state.shares.get_mut(&sender).unwrap();
        shares_batches_map.insert(instance, shares_deser);

        // Pace dealing: once `n-t` distinct senders have returned shares for the
        // in-flight batch (`cursor - 1`), deal the next batch. This keeps at most one
        // ACSS instance in flight at a time so the module can reclaim its memory.
        if self.rand_sharings_state.acss_dispatch_cursor > 0{
            let inflight = self.rand_sharings_state.acss_dispatch_cursor - 1;
            let done = self.rand_sharings_state.shares.values()
                .filter(|m| m.contains_key(&inflight)).count();
            if done >= self.num_nodes - self.num_faults{
                self.dispatch_next_acss_batch().await;
            }
        }

        self.verify_sender_termination(sender).await;
    }

    pub async fn handle_sh2t_term_msg(&mut self, instance: usize, sender: usize, shares: Option<Vec<LargeFieldSer>>){
        log::info!("Received Sh2t shares from sender {} for batch {}", sender, instance);
        if shares.is_none(){
            log::error!("Abort 2t-sharing protocol of dealer {} and terminate MPC", sender);
            return;
        }

        if self.rand_sharings_state.rand_sharings_mult.len() > 0{
            log::info!("Finished processing random sharings, ignoring ACSS and SH2t for all subsequent batches and senders: sender {}", sender);
            return;
        }
        let shares_deser: Vec<FieldElement<F>> = deserialize_shares_async(shares.unwrap()).await;

        if !self.rand_sharings_state.sh2t_shares.contains_key(&sender){
            self.rand_sharings_state.sh2t_shares.insert(sender, HashMap::default());
        }

        let shares_batches_map = self.rand_sharings_state.sh2t_shares.get_mut(&sender).unwrap();
        shares_batches_map.insert(instance, shares_deser);

        // Pace dealing of the Sh2t module identically to ACSS above.
        if self.rand_sharings_state.sh2t_dispatch_cursor > 0{
            let inflight = self.rand_sharings_state.sh2t_dispatch_cursor - 1;
            let done = self.rand_sharings_state.sh2t_shares.values()
                .filter(|m| m.contains_key(&inflight)).count();
            if done >= self.num_nodes - self.num_faults{
                self.dispatch_next_sh2t_batch().await;
            }
        }

        self.verify_sender_termination(sender).await;
    }

    pub async fn verify_sender_termination(&mut self, sender: usize){
        if !self.rand_sharings_state.shares.contains_key(&sender) || !self.rand_sharings_state.sh2t_shares.contains_key(&sender) || !self.output_mask_state.avss_shares.contains_key(&sender){
            log::debug!("ACSS, Sh2t, and AVSS not completed for sender {} for all batches", sender);
            return;
        }
        if self.rand_sharings_state.acss_completed_parties.contains(&sender){
            log::debug!("ACSS, Sh2t, and AVSS already completed for sender {} for all batches", sender);
            return;
        }
        let shares_batches_map = self.rand_sharings_state.shares.get_mut(&sender).unwrap();
        let share_2t_batches_map = self.rand_sharings_state.sh2t_shares.get_mut(&sender).unwrap();
        if shares_batches_map.len() == NUM_ACSS_BATCHES &&
            share_2t_batches_map.len() == NUM_SH2T_BATCHES &&
            self.output_mask_state.avss_shares.contains_key(&sender){
            // ACSS is complete. Wait for sh2t sharings now
            log::info!("ACSS, ACSS Input, Sh2t, and AVSS completed for sender {} for all batches", sender);
            log::info!("Batches info: {:?} {:?}", shares_batches_map.keys(),share_2t_batches_map.keys());
            self.rand_sharings_state.acss_completed_parties.insert(sender);

            if self.rand_sharings_state.acss_completed_parties.len() == self.num_nodes-self.num_faults{
                let coins: Vec<consensus::LargeFieldSer> = (0..crate::context::NUM_CONSENSUS_COINS).into_iter().map(|x| consensus::LargeField::from(x as u64).to_bytes_be()).collect();
                let parties_set: Vec<usize> = self.rand_sharings_state.acss_completed_parties.clone().into_iter().collect();
                let ser_set = bincode::serialize(&parties_set).unwrap();
                let _status = self.acs_event_send.send((1, ser_set, coins)).await;
            }
            self.verify_termination().await;
        }
    }

    pub async fn handle_acs_output(&mut self, partyset: Vec<u8>){
        let deser_set: Vec<usize> = bincode::deserialize(&partyset).unwrap();
        self.rand_sharings_state.acs_output.extend(deser_set);
        // Check if all parties have completed ACSS and 2t-sharing
        self.verify_termination().await;
    }

    pub async fn verify_termination(&mut self){
        log::info!("Checking termination for random sharings");
        if self.rand_sharings_state.combine_started{
            // The combine already ran (or is running on rayon right now).
            return;
        } 
        if self.rand_sharings_state.acs_output.len() > 0{
            let mut flag = true;
            for party in self.rand_sharings_state.acs_output.clone().into_iter(){
                flag =  flag && self.rand_sharings_state.acss_completed_parties.contains(&party);
            }
            if flag{
                // All parties in the ACS state have completed ACSS and 2t-sharing
                // Generate random sharings
                // Vandermonde matrix
                
                let x_values: Vec<FieldElement<F>> = (2..self.num_faults+3).into_iter().map(|x| FieldElement::<F>::from(x as u64)).collect();
                let vandermonde_matrix = Self::vandermonde_matrix(x_values, 2*self.num_faults+1);
                
                // Build party-accumulated share vectors. Batch sizes are read into
                // locals first because the grouping now borrows `self` mutably.
                let (rand_bit_batch_size, mult_batch_size, zero_batch_size) =
                    (self.rand_bit_batch_size, self.mult_batch_size, self.zero_batch_size);
                let acs_indexed_rand_bit_group = self.gen_random_sharings(RAND_BIT_ACSS_BATCH, rand_bit_batch_size);
                let acs_indexed_mult_group = self.gen_random_sharings(MULT_ACSS_BATCH, mult_batch_size);

                let acs_indexed_2t_share_groups = self.gen_2t_sharings(ZERO_SH2T_BATCH, zero_batch_size);

                // Claim the combine before yielding. The three jobs below are the
                // largest compute in the protocol, and `rayon_async` suspends this
                // task while they run, so ACSS/Sh2t/ACS messages *will* be
                // processed in the middle of them and will re-enter
                // `verify_termination`. The flag is what stops preprocessing from
                // running twice.
                self.rand_sharings_state.combine_started = true;

                // Multiply each vector with the indexed vector in the Vandermonde
                // matrix. All three batches go out as a single rayon job: they are
                // independent, they share the Vandermonde matrix, and one dispatch
                // keeps the `select!` loop free for the whole combine rather than
                // for three separate windows.
                let vdm_job = vandermonde_matrix.clone();
                let (rand_sharings_bits, mut rand_sharings_mult, mut rand_sharings_2t_mult) =
                    rayon_async(move || {
                        let bits: Vec<FieldElement<F>> = acs_indexed_rand_bit_group.into_par_iter()
                            .map(|x| Self::matrix_vector_multiply(&vdm_job, &x))
                            .flatten().collect();
                        let mult: Vec<FieldElement<F>> = acs_indexed_mult_group.into_par_iter()
                            .map(|x| Self::matrix_vector_multiply(&vdm_job, &x))
                            .flatten().collect();
                        let mult_2t: Vec<FieldElement<F>> = acs_indexed_2t_share_groups.into_par_iter()
                            .map(|x| Self::matrix_vector_multiply(&vdm_job, &x))
                            .flatten().collect();
                        (bits, mult, mult_2t)
                    }).await;

                log::info!("Completed preprocessing and generated {} random sharings for random bits, {} random sharings for multiplication, and {} random 2t sharings",
                        rand_sharings_bits.len(), rand_sharings_mult.len(), rand_sharings_2t_mult.len());

                // Every random bit consumes one `r` from this batch, squared through
                // the multiplication protocol below.
                self.rand_sharings_state.rand_sharings_inputs = (rand_sharings_bits.clone(), rand_sharings_bits.clone());
                self.mix_circuit_state.rand_bit_inp_shares.extend(rand_sharings_bits);

                // Allocate 2n sharings to common coins
                let rand_sharings_coin =  rand_sharings_mult.split_off(rand_sharings_mult.len()- self.total_sharings_for_coins);

                // Carve the circuit's reservation off the front, into buffers the
                // depth table indexes. What is left keeps serving the engine's own
                // multiplications — random bit squaring and verification — from
                // the front, as before. Splitting the two apart is what lets the
                // circuit's slices stay at fixed offsets: verification draws can
                // no longer shift them.
                let app_rand_total = self.app_preprocessing.rand_total();
                let app_zero_total = self.app_preprocessing.zero_total();
                if rand_sharings_mult.len() < app_rand_total || rand_sharings_2t_mult.len() < app_zero_total{
                    log::error!("Preprocessing fell short of the circuit's reservation: {} masks and {} zero sharings needed, {} and {} generated",
                        app_rand_total, app_zero_total, rand_sharings_mult.len(), rand_sharings_2t_mult.len());
                }
                let app_rand: Vec<FieldElement<F>> =
                    rand_sharings_mult.drain(0..app_rand_total.min(rand_sharings_mult.len())).collect();
                let app_zero: Vec<FieldElement<F>> =
                    rand_sharings_2t_mult.drain(0..app_zero_total.min(rand_sharings_2t_mult.len())).collect();
                // The application's random wire sharings come next, at a fixed
                // offset for the same reason the mask slices do: every party
                // must read the same sharing as the same wire.
                let num_wire_sharings = self.random_wires.sharings;
                if rand_sharings_mult.len() < num_wire_sharings{
                    log::error!("Preprocessing fell short of the application's random wires: {} sharings needed, {} left",
                        num_wire_sharings, rand_sharings_mult.len());
                }
                let app_wire_sharings: Vec<FieldElement<F>> =
                    rand_sharings_mult.drain(0..num_wire_sharings.min(rand_sharings_mult.len())).collect();
                log::info!("Reserved {} masks and {} zero sharings for the circuit's {} depths and {} random wire sharings; {} and {} left for the engine",
                    app_rand.len(), app_zero.len(), self.app_preprocessing.num_depths(), app_wire_sharings.len(),
                    rand_sharings_mult.len(), rand_sharings_2t_mult.len());
                self.app_preprocessing.fill(app_rand, app_zero);
                self.rand_sharings_state.app_wire_sharings = app_wire_sharings;

                // Add sharings and coins to state
                self.rand_sharings_state.rand_sharings_mult.extend(rand_sharings_mult);
                self.rand_sharings_state.rand_sharings_coin.extend(rand_sharings_coin);
                self.rand_sharings_state.rand_2t_sharings_mult.extend(rand_sharings_2t_mult);    
                
                // Clear acss sharings now
                self.rand_sharings_state.shares.clear();
                self.rand_sharings_state.sh2t_shares.clear();
                // The per-party input ACSS shares were just consumed by
                // `gen_input_sharings()` above and are not read again (late
                // senders are short-circuited by the cleared `shares` map). Free
                // them alongside the other consumed ACSS share buffers.
                self.mix_circuit_state.input_acss_shares.clear();

                self.generate_random_mask_shares(self.rand_sharings_state.acs_output.clone(),vandermonde_matrix).await;
                self.init_random_shared_bits_preparation().await;
            }
        }
    }

    /// Constructs the Vandermonde matrix for a given set of x-values. Note that the x-values are parties and are converted to the ith root of unity for the evaluation
    pub fn vandermonde_matrix(x_values: Vec<FieldElement<F>>, y_vals_target: usize) -> Vec<Vec<FieldElement<F>>> {
        let n = x_values.len();
        let mut matrix = vec![vec![FieldElement::<F>::zero(); y_vals_target]; n];

        for (row, x) in x_values.iter().enumerate() {
            let mut value = FieldElement::<F>::one();
            for col in 0..y_vals_target {
                matrix[row][col] = value.clone();
                value = value * x;
            }
        }
        matrix
    }

    /// Takes the vector as a slice so callers can hand it a chunk of a larger
    /// buffer without copying that chunk out first.
    pub fn matrix_vector_multiply(
        matrix: &Vec<Vec<FieldElement<F>>>,
        vector: &[FieldElement<F>],
    ) -> Vec<FieldElement<F>> {
        matrix
            .iter()
            .map(|row| {
                row.iter()
                    .zip(vector)
                    .fold(FieldElement::<F>::zero(), |sum, (a, b)| sum.add(a.mul(b)))
            })
            .collect()
    }

    pub fn gen_random_sharings(&mut self, batch: usize, batch_size: usize)-> Vec<Vec<FieldElement<F>>>{
        let acs_output = std::mem::take(&mut self.rand_sharings_state.acs_output);
        let grouped = Self::group_batch_by_position(
            &mut self.rand_sharings_state.shares,
            &acs_output,
            self.num_nodes,
            batch,
            batch_size,
        );
        self.rand_sharings_state.acs_output = acs_output;
        grouped
    }

    pub fn gen_2t_sharings(&mut self, batch: usize, batch_size: usize) -> Vec<Vec<FieldElement<F>>>{
        let acs_output = std::mem::take(&mut self.rand_sharings_state.acs_output);
        let grouped = Self::group_batch_by_position(
            &mut self.rand_sharings_state.sh2t_shares,
            &acs_output,
            self.num_nodes,
            batch,
            batch_size,
        );
        self.rand_sharings_state.acs_output = acs_output;
        grouped
    }

    /// Group one batch's contributions by position: group `i` collects the
    /// `i`-th value dealt by every party in the ACS output set, ready to be
    /// combined through the Vandermonde matrix into `t+1` sharings.
    ///
    /// The batch is *moved* out of `shares_per_party` as it is regrouped. Every
    /// caller is on the path that ends in `shares.clear()` / `sh2t_shares.clear()`
    /// a few lines later, so the map's copy is dead the moment it has been
    /// regrouped; copying it first meant holding the whole dealt batch twice
    /// (`batch_size` x `|acs_output|` field elements) at the preprocessing peak.
    /// The party's entry itself is left in place so `verify_sender_termination`
    /// still sees a completed sender.
    fn group_batch_by_position(
        shares_per_party: &mut HashMap<usize, HashMap<usize, Vec<FieldElement<F>>>>,
        acs_output: &HashSet<Replica>,
        num_nodes: usize,
        batch: usize,
        batch_size: usize,
    ) -> Vec<Vec<FieldElement<F>>>{
        let mut indexed_share_groups: Vec<Vec<FieldElement<F>>> = vec![Vec::new(); batch_size];
        for party in 0..num_nodes{
            if !acs_output.contains(&party){
                continue;
            }
            let Some(batches) = shares_per_party.get_mut(&party) else {
                log::error!("No sharings recorded for party {} in the ACS output set", party);
                continue;
            };
            let Some(mut shares_batch) = batches.remove(&batch) else {
                log::error!("Batch {} not found in sharings of party {}", batch, party);
                continue;
            };
            if shares_batch.len() < batch_size{
                log::error!("Party {} dealt {} values in batch {}, expected {}",
                    party, shares_batch.len(), batch, batch_size);
            }
            shares_batch.truncate(batch_size);
            for (index, share) in shares_batch.into_iter().enumerate(){
                indexed_share_groups[index].push(share);
            }
        }
        indexed_share_groups
    }
    //Invoke this function once you terminate the protocol
    pub async fn terminate(&mut self, status: String, value: Vec<u8>) {
        let rbc_sync_msg = ProtSyncMsg{
            id: 1,
            status,
            value
        };

        let ser_msg = bincode::serialize(&rbc_sync_msg).unwrap();
        let cancel_handler = self
            .sync_send
            .send(
                0,
                SyncMsg {
                    sender: self.myid,
                    state: SyncState::COMPLETED,
                    value: ser_msg,
                },
            )
            .await;
        self.add_cancel_handler(cancel_handler);
    }
}
/// Deserialise a share batch on rayon without parking the caller.
///
/// This runs on every ACSS and Sh2t termination message, so it is the highest
/// frequency rayon site in the engine: `n` senders times the number of batches.
/// Each batch is cheap per element but large, and it is reached from a
/// `handle_*` on the message path, which is exactly where parking the
/// `Context` task turns "a message arrived" into "the inbox stops draining".
async fn deserialize_shares_async<F: ProtocolField>(
    shares: Vec<LargeFieldSer>,
) -> Vec<FieldElement<F>> {
    rayon_async(move || {
        shares.into_par_iter()
            .map(|x| F::from_bytes_be(&x).unwrap())
            .collect()
    }).await
}
