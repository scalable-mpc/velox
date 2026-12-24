//! An end-to-end check of the public reveal, through the Planner.
//!
//! Every party deals `k` inputs. The circuit is two op-depths:
//!
//! 1. `DotProduct` over dealer 0's wires, two gates: `x_0 · x_1`, a
//!    length-1 pair that the Planner pads, and `Σ_j x_j · x_{k−1−j}`, of
//!    length `k`. So the run also has verified inner-product tuples, and the
//!    multiplication path runs alongside the reveal.
//! 2. `Reveal` every input wire blinded by a random sharing, `[x_i] + [r_i]`,
//!    with the `[r_i]` drawn as random wires the Planner passes through —
//!    the reveal's contract, done by hand. `Reveal` runs over every field,
//!    so the probe does too.
//! 3. `Done` with the blinds `[r_i]` and the two inner products as output
//!    wires.
//!
//! The engine's `MaskedMultiply` is not probed here: the Planner reaches it
//! only through `FixedMul`, which needs a Mersenne prime field and is covered
//! end to end by `bristol_circuit` on `testdata/circuits/comparison.arith`, in
//! the scalable-mpc/bristol-circuits repository.
//!
//! When the output is reconstructed — verified and agreed, which is when
//! `on_output` fires — each party checks its own block: `revealed_i − r_i`
//! must be the input it dealt, and dealer 0 checks the inner products. The result is
//! one log line, `reveal_probe: N reveals verified`, which the fixture greps
//! for; a mismatch is an error naming the wire.

use std::collections::HashMap;

use anyhow::{bail, Result};
use async_trait::async_trait;
use velox::{FieldElement, Op, OpDepthInput, OpParams, OpResult, OpType, PlannerApplication, PlannerCounts, ProtocolField, RandomWireShares};

pub struct RevealProbe<F: ProtocolField> {
    num_nodes: usize,
    my_id: usize,
    /// Inputs per party.
    k: usize,

    /// What this party dealt, kept to check against.
    my_inputs: Vec<FieldElement<F>>,
    /// Input sharings by dealer.
    input_wires: HashMap<usize, Vec<FieldElement<F>>>,
    /// The blinds, one per input wire across all dealers.
    blinds: Option<Vec<FieldElement<F>>>,
    /// The public values the reveal returned.
    revealed: Option<Vec<FieldElement<F>>>,
    /// The depth-1 inner products, kept until they go out as the last output
    /// wires.
    products: Option<Vec<FieldElement<F>>>,
    circuit_started: bool,
}

impl<F: ProtocolField> RevealProbe<F> {
    pub fn new(num_nodes: usize, my_id: usize, k: usize) -> Result<Self> {
        if k < 2 {
            bail!("the probe multiplies the first two inputs, so it needs at least 2 per party");
        }
        Ok(Self {
            num_nodes,
            my_id,
            k,
            my_inputs: Vec::new(),
            input_wires: HashMap::new(),
            blinds: None,
            revealed: None,
            products: None,
            circuit_started: false,
        })
    }

    /// Input wires across all dealers, in dealer order.
    fn input_wires_in_dealer_order(&self) -> Vec<FieldElement<F>> {
        (0..self.num_nodes)
            .flat_map(|dealer| self.input_wires[&dealer].iter().cloned())
            .collect()
    }

    fn start_circuit_when_ready(&mut self) -> Result<OpDepthInput<F>> {
        if self.circuit_started || self.blinds.is_none() || self.input_wires.len() < self.num_nodes {
            return Ok(OpDepthInput::Waiting);
        }
        self.circuit_started = true;
        let dealer_0 = &self.input_wires[&0];
        let reversed: Vec<FieldElement<F>> = dealer_0.iter().rev().cloned().collect();
        log::info!("reveal_probe: all {} dealers in; inner products of length 1 and {} over dealer 0's wires", self.num_nodes, self.k);
        OpDepthInput::op(
            1,
            Op::DotProduct {
                x: vec![vec![dealer_0[0].clone()], dealer_0.clone()],
                y: vec![vec![dealer_0[1].clone()], reversed],
            },
        )
    }

    /// The two inner products of op-depth 1, in plaintext.
    fn expected_products(inputs: &[FieldElement<F>]) -> [FieldElement<F>; 2] {
        let reversed_sum = inputs.iter().zip(inputs.iter().rev()).fold(FieldElement::<F>::zero(), |acc, (a, b)| acc + a * b);
        [&inputs[0] * &inputs[1], reversed_sum]
    }

    /// The check, as a function of what the run produced. `outputs` are the
    /// `n·k` blinds followed by the two inner products.
    pub fn check(
        my_id: usize,
        k: usize,
        my_inputs: &[FieldElement<F>],
        revealed: &[FieldElement<F>],
        outputs: &[FieldElement<F>],
    ) -> Result<usize> {
        let total = revealed.len();
        if outputs.len() != total + 2 {
            bail!("expected {} output wires ({} blinds and two inner products), got {}", total + 2, total, outputs.len());
        }
        let blinds = &outputs[..total];
        let products = &outputs[total..];
        let mut verified = 0;
        for (j, x) in my_inputs.iter().enumerate() {
            let wire = my_id * k + j;
            let unblinded = &revealed[wire] - &blinds[wire];
            if unblinded != *x {
                bail!("wire {} (party {}, input {}): revealed − blind does not match the input dealt", wire, my_id, j);
            }
            verified += 1;
        }
        if my_id == 0 && products != Self::expected_products(my_inputs) {
            bail!("the inner-product wires do not match x_0 · x_1 and Σ_j x_j · x_{{k−1−j}}");
        }
        Ok(verified)
    }
}

#[async_trait]
impl<F: ProtocolField> PlannerApplication<F> for RevealProbe<F> {
    fn preprocessing_count(&self) -> PlannerCounts {
        // Op-depth 1 has two inner products of length at most k; op-depth 2
        // reveals every blinded input wire. One random sharing per wire, as
        // its blind.
        let wires = self.num_nodes * self.k;
        PlannerCounts::new(vec![OpParams::new(OpType::DotProduct { len: self.k }, 2), OpParams::new(OpType::Reveal, wires)], wires + 2)
            .with_random_wires(0, wires)
    }

    async fn inputs(&mut self) -> Vec<FieldElement<F>> {
        self.my_inputs = (0..self.k).map(|_| F::rand()).collect();
        self.my_inputs.clone()
    }

    async fn input_sharing_termination(&mut self, party: usize, shares: Vec<FieldElement<F>>) -> Result<OpDepthInput<F>> {
        if self.circuit_started {
            return Ok(OpDepthInput::Waiting);
        }
        if shares.len() != self.k {
            bail!("dealer {} shared {} inputs, expected {}", party, shares.len(), self.k);
        }
        self.input_wires.insert(party, shares);
        self.start_circuit_when_ready()
    }

    async fn on_preprocessing_complete(&mut self, wires: RandomWireShares<F>) -> Result<OpDepthInput<F>> {
        if wires.sharings.len() != self.num_nodes * self.k {
            bail!("asked for {} random sharings, got {}", self.num_nodes * self.k, wires.sharings.len());
        }
        self.blinds = Some(wires.sharings);
        self.start_circuit_when_ready()
    }

    async fn on_depth_complete(&mut self, depth: usize, result: OpResult<F>) -> Result<OpDepthInput<F>> {
        match depth {
            1 => {
                let results = result.shares()?;
                if results.len() != 2 {
                    bail!("unexpected inner-product completion: {} results", results.len());
                }
                // Keep the inner products as the last output wires; reveal the blinded inputs.
                self.products = Some(results);
                let blinds = self.blinds.as_ref().unwrap();
                let blinded: Vec<FieldElement<F>> = self.input_wires_in_dealer_order().iter().zip(blinds.iter()).map(|(w, r)| w + r).collect();
                log::info!("reveal_probe: revealing {} blinded input wires", blinded.len());
                OpDepthInput::op(2, Op::Reveal { x: blinded })
            }
            2 => {
                let values = result.public()?;
                if values.len() != self.num_nodes * self.k {
                    bail!("unexpected reveal completion: {} values", values.len());
                }
                self.revealed = Some(values);
                let Some(products) = self.products.take() else {
                    bail!("the reveal completed before the inner products did");
                };
                let mut outputs = self.blinds.clone().unwrap();
                outputs.extend(products);
                log::info!("reveal_probe: reveal complete, reconstructing {} blinds and the inner products", outputs.len() - 2);
                Ok(OpDepthInput::Done(outputs))
            }
            _ => bail!("unexpected completion of op-depth {}", depth),
        }
    }

    async fn on_output(&mut self, outputs: Vec<FieldElement<F>>) -> Result<()> {
        let Some(revealed) = self.revealed.as_ref() else {
            bail!("output reconstructed before the reveal completed");
        };
        match Self::check(self.my_id, self.k, &self.my_inputs, revealed, &outputs) {
            Ok(n) => {
                log::info!("reveal_probe: {} reveals verified", n);
                Ok(())
            }
            Err(err) => {
                log::error!("reveal_probe: FAILED: {:#}", err);
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! The application against a plaintext engine: shares are the values
    //! themselves, multiply is the product, reveal is the identity.

    use super::*;
    use velox::fields::Mersenne61Field;

    type F = Mersenne61Field;

    fn elem(x: u64) -> FieldElement<F> {
        FieldElement::<F>::from(x)
    }

    /// The probe hosted by the Planner over the engine's default field — the
    /// degree-4 extension of Mersenne-61, which is not a Mersenne prime field —
    /// against a plaintext engine: the blinds pass through as random wires,
    /// op-depth 1 is one engine inner-product batch, op-depth 2 one engine
    /// reveal.
    #[tokio::test]
    async fn runs_through_the_planner_and_verifies() {
        use velox::{Application, DepthInput, Planner};
        type D = velox::fields::DefaultField;
        let e = |x: u64| FieldElement::<D>::from(x);
        let (n, k) = (3, 3);
        let mut app = RevealProbe::<D>::new(n, 1, k).unwrap();
        let mine = PlannerApplication::inputs(&mut app).await;
        assert_eq!(mine.len(), k);
        let mut planner = Planner::new(app).unwrap();
        assert_eq!(planner.random_wires(), velox::RandomWires::new(0, n * k));
        let counts = planner.preprocessing_count();
        assert_eq!((counts.gates_per_depth.clone(), counts.output), (vec![2, 0], n * k + 2));
        assert_eq!(counts.dot_product_len_per_depth, vec![k, 0]);

        let blinds: Vec<_> = (0..n * k).map(|i| e(100 + i as u64)).collect();
        assert!(planner.on_preprocessing_complete(RandomWireShares::new(Vec::new(), blinds.clone())).await.unwrap().is_waiting());
        // Dealers 0 and 2 supply fixed values, dealer 1 is this party.
        assert!(planner.input_sharing_termination(0, vec![e(3), e(5), e(2)]).await.unwrap().is_waiting());
        assert!(planner.input_sharing_termination(2, vec![e(7), e(9), e(4)]).await.unwrap().is_waiting());
        let DepthInput::DotProduct { depth, x, y } = planner.input_sharing_termination(1, mine.clone()).await.unwrap() else {
            panic!("all dealers in: the inner products should start");
        };
        assert_eq!((depth, x.len()), (1, 2));
        assert_eq!(x[0], vec![e(3), e(0), e(0)], "the length-1 pair is padded with zeros");
        assert_eq!(y[1], vec![e(2), e(5), e(3)], "dealer 0's wires, reversed");

        let products: Vec<_> = x.iter().zip(&y).map(|(a, b)| a.iter().zip(b).fold(e(0), |acc, (u, v)| acc + u * v)).collect();
        assert_eq!(products, vec![e(15), e(3 * 2 + 5 * 5 + 2 * 3)]);
        let DepthInput::Reveal { depth, values } = planner.on_depth_complete(1, products.clone()).await.unwrap() else {
            panic!("the inner products should trigger the reveal");
        };
        assert_eq!((depth, values.len()), (2, n * k));
        assert_eq!(values[0], e(3) + &blinds[0], "each wire is revealed under its blind");

        let DepthInput::Done(outputs) = planner.on_reveal_complete(2, values).await.unwrap() else {
            panic!("the reveal should finish the circuit");
        };
        assert_eq!(outputs.len(), n * k + 2);
        assert_eq!(outputs[n * k..], products[..]);
        planner.on_output(outputs).await.unwrap();
    }

    #[test]
    fn check_catches_a_shifted_reveal() {
        let (k, my_id) = (2, 0);
        let mine = vec![elem(3), elem(5)];
        let blinds: Vec<_> = (0..4).map(|i| elem(10 + i)).collect();
        let mut revealed: Vec<_> = vec![&mine[0] + &blinds[0], &mine[1] + &blinds[1], elem(0), elem(0)];
        let mut outputs = blinds.clone();
        outputs.extend([elem(15), elem(30)]);
        assert_eq!(RevealProbe::<F>::check(my_id, k, &mine, &revealed, &outputs).unwrap(), 2);

        revealed[1] = &revealed[1] + elem(1);
        let err = RevealProbe::<F>::check(my_id, k, &mine, &revealed, &outputs).unwrap_err();
        assert!(err.to_string().contains("wire 1"), "{err}");

        revealed[1] = &revealed[1] - elem(1);
        outputs[5] = elem(31);
        assert!(RevealProbe::<F>::check(my_id, k, &mine, &revealed, &outputs).unwrap_err().to_string().contains("inner-product"));
        assert!(RevealProbe::<F>::check(1, k, &mine, &revealed, &outputs).is_err(), "party 1's block is zeros here");
    }
}
