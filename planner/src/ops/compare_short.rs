//! `CompareShort { a, b, k }` — `[a < b]` for `a, b` in `[0, 2^k)`, as a
//! sharing of 0 or 1. A comparison of short values: its carry tree has `k`
//! bits, not the `p_bits` of `Compare`.
//!
//! `v = 2^k + a − b` is in `[1, 2^{k+1})`, and its bit `k` is 1 exactly
//! when `a ≥ b`. [`Mod2m`] with `m = k` gives `[v mod 2^k]`, so
//!
//! `[a < b] = 1 − ([v] − [v mod 2^k]) · 2^{−k}`
//!
//! — `v − (v mod 2^k)` is `2^k` times bit `k`, and `2^{−k} = 2^{p_bits − k}`
//! over the Mersenne prime `p = 2^p_bits − 1`.
//!
//! The domain `v < 2^{k+1} ≤ 2^{p_bits−1−κ}` of `Mod2m` gives
//! `1 ≤ k ≤ p_bits − 2 − κ`: up to 19 at p_bits = 61 (κ = 40), none at 31.
//! The reveal opens `v + r` with the 60 low bits of an edaBit, so it hides
//! `v` up to a statistical distance of `2^{k+1−60} ≤ 2^{−κ}`.
//!
//! Rounds: `1 + ⌈log₂ k⌉` (5 at k = 16). Steps: those of `Mod2m { m: k }`.
//! Preprocessing: one edaBit per element.

use anyhow::{bail, Result};
use fields::ProtocolField;

use crate::{api::application::OpResult, primitives::{edabit::EdaBit, mersenne}};

use super::{
    mod2m::{self, Mod2m, STATISTICAL_MASK_BITS},
    EngineOperands, Operation, OpStep, E,
};

/// `1 ≤ k ≤ p_bits − 2 − κ`. Checked both when the plan is compiled and when
/// the op is run.
pub fn check_k(k: usize, p_bits: usize) -> Result<()> {
    let max = p_bits.saturating_sub(2 + STATISTICAL_MASK_BITS);
    if k == 0 || k > max {
        if max == 0 {
            bail!("CompareShort needs a p_bits above {}, and this field has p_bits = {}", 2 + STATISTICAL_MASK_BITS, p_bits);
        }
        bail!("CompareShort of {} bits is outside 1..={} for an {}-bit field", k, max, p_bits);
    }
    Ok(())
}

/// The steps of `Mod2m { m: k }`: `CompareShort` adds only local work.
pub fn steps(k: usize) -> Vec<OpStep> {
    mod2m::steps(k)
}

pub struct CompareShort<F: ProtocolField> {
    /// `[v] = 2^k + [a] − [b]`.
    v: Vec<E<F>>,
    k: usize,
    /// Boxed because `Operation::into_result` takes `Box<Self>`.
    mod2m: Box<Mod2m<F>>,
}

impl<F: ProtocolField> CompareShort<F> {
    /// Builds `[v] = 2^k + [a] − [b]` and hands it to `Mod2m { m: k }`.
    pub fn new(a: Vec<E<F>>, b: Vec<E<F>>, k: usize, eda: Vec<EdaBit<F>>) -> Self {
        let offset = mersenne::pow2::<F>(k);
        let v: Vec<E<F>> = a.iter().zip(&b).map(|(a, b)| &offset + a - b).collect();
        let mod2m = Box::new(Mod2m::new(v.clone(), k, eda));
        Self { v, k, mod2m }
    }
}

impl<F: ProtocolField> Operation<F> for CompareShort<F> {
    fn operands(&self, step: usize) -> EngineOperands<F> {
        self.mod2m.operands(step)
    }

    fn on_step_complete(&mut self, step: usize, results: Vec<E<F>>) -> Result<()> {
        self.mod2m.on_step_complete(step, results)
    }

    fn into_result(self: Box<Self>) -> OpResult<F> {
        let OpResult::Shares(low) = self.mod2m.into_result() else { unreachable!("Mod2m returns shares") };
        let inverse = mersenne::pow2::<F>(mersenne::p_bits::<F>() - self.k);
        let one = E::<F>::one();
        OpResult::Shares(self.v.iter().zip(&low).map(|(v, low)| &one - (v - low) * &inverse).collect())
    }
}
