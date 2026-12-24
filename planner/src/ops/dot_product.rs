//! `DotProduct { x, y }` — `Σ_j x[k][j] · y[k][j]` for each pair `k`.
//!
//! Rounds: 1. Steps: one inner-product batch, one gate for each pair.
//! An inner product costs one multiplication gate, whatever its length.
//!
//! The engine needs one length for all the vectors of a batch. Pairs can
//! have different lengths here: the op pads the short vectors with zeros to
//! the longest length of the op. The zeros add nothing to the sums.

use anyhow::Result;
use fields::ProtocolField;

use crate::api::application::{OpType, OpResult};

use super::{no_such_step, EngineOperationType, EngineOperands, Operation, OpStep, E};

pub fn steps() -> Vec<OpStep> {
    vec![OpStep::new(EngineOperationType::DotProduct, 1)]
}

/// The longest vector of the pairs: the gate length that the op gives to
/// the engine.
pub fn gate_len<F: ProtocolField>(x: &[Vec<E<F>>], y: &[Vec<E<F>>]) -> usize {
    x.iter().chain(y.iter()).map(Vec::len).max().unwrap_or(0)
}

pub struct DotProduct<F: ProtocolField> {
    /// Padded to one length.
    x: Vec<Vec<E<F>>>,
    y: Vec<Vec<E<F>>>,
    out: Vec<E<F>>,
}

impl<F: ProtocolField> DotProduct<F> {
    pub fn new(mut x: Vec<Vec<E<F>>>, mut y: Vec<Vec<E<F>>>) -> Self {
        let len = gate_len(&x, &y);
        for v in x.iter_mut().chain(y.iter_mut()) {
            v.resize(len, E::<F>::zero());
        }
        Self { x, y, out: Vec::new() }
    }
}

impl<F: ProtocolField> Operation<F> for DotProduct<F> {
    fn operands(&self, _step: usize) -> EngineOperands<F> {
        EngineOperands::DotProduct { x: self.x.clone(), y: self.y.clone() }
    }

    fn on_step_complete(&mut self, step: usize, results: Vec<E<F>>) -> Result<()> {
        match step {
            0 => Ok(self.out = results),
            _ => Err(no_such_step(OpType::DotProduct { len: self.x.first().map_or(0, Vec::len) }, step)),
        }
    }

    fn into_result(self: Box<Self>) -> OpResult<F> {
        OpResult::Shares(self.out)
    }
}
