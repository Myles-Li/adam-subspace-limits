import Mathlib
open Finset Filter Topology
noncomputable section
namespace Teach

-- Prefix length and incoming state may vary with the length of the constant run.
lemma vanish {b B : ℝ} (hb : 0 ≤ b) (hl : b < 1)
    (u : ℕ → ℝ) (hu : ∀ n, |u n| ≤ B) :
    Tendsto (fun n => b^n*u n) atTop (𝓝 0) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  simp only [sub_zero,Real.norm_eq_abs]
  have h := (tendsto_pow_atTop_nhds_zero_of_lt_one hb hl).mul_const B
  rw [zero_mul] at h
  apply squeeze_zero (fun n => abs_nonneg _) _ h
  intro n
  rw [abs_mul,abs_of_nonneg (pow_nonneg hb _)]
  exact mul_le_mul_of_nonneg_left (hu n) (pow_nonneg hb _)

def biasRun (b g : ℝ) (x : ℕ → ℝ) (p : ℕ → ℕ) (n : ℕ) :=
    (b^n*x n + (1-b^n)*g)/(1-b^(n+p n))

lemma runLimit {b B : ℝ} (hb : 0 ≤ b) (hl : b < 1)
    (u : ℕ → ℝ) (hu : ∀ n, |u n| ≤ B) (p : ℕ → ℕ) (g : ℝ) :
    Tendsto (biasRun b g u p) atTop (𝓝 g) := by
  have h := vanish hb hl u hu
  have k := tendsto_pow_atTop_nhds_zero_of_lt_one hb hl
  have e : Tendsto (fun n => b^(n+p n)) atTop (𝓝 0) := by
    simp only [pow_add]
    exact vanish (B := 1) hb hl _ (fun n => by
      rw [abs_of_nonneg (pow_nonneg hb _)]
      exact pow_le_one₀ hb hl.le)
  have res := (h.add ((tendsto_const_nhds (x := (1:ℝ)) |>.sub k).mul_const g)).div
    (tendsto_const_nhds (x := (1:ℝ)) |>.sub e) (by norm_num)
  simpa only [zero_add,sub_zero,one_mul,div_one,biasRun] using! res

theorem dwell {b c B C g : ℝ} (hb : 0 ≤ b) (hl : b < 1) (hc : 0 ≤ c) (hk : c < 1)
    (m v : ℕ → ℝ) (hm : ∀ n, |m n| ≤ B) (hv : ∀ n, |v n| ≤ C)
    (p : ℕ → ℕ) (hg : g ≠ 0) :
    Tendsto (fun n => biasRun b g m p n / Real.sqrt (biasRun c (g^2) v p n))
      atTop (𝓝 (g/|g|)) := by
  have h := runLimit hb hl m hm p g
  have k := (runLimit hc hk v hv p (g^2)).sqrt
  rw [Real.sqrt_sq_eq_abs] at k
  exact h.div k (abs_ne_zero.mpr hg)

-- A bounded envelope tending to zero controls all averages, including
-- triangular arrays with different initial states for each total horizon.
lemma triangular (x : ℕ → ℕ → ℝ) (err : ℕ → ℝ) (t : ℝ)
    (h : ∀ n i, |x n i - t| ≤ err i) (lim : Tendsto err atTop (𝓝 0)) :
    Tendsto (fun n : ℕ => (n⁻¹ : ℝ) * ∑ i ∈ range n, (x n i - t)) atTop (𝓝 0) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  simp only [sub_zero,Real.norm_eq_abs]
  apply squeeze_zero (fun n => abs_nonneg _) _ lim.cesaro
  intro n
  rw [abs_mul,abs_of_nonneg (by positivity : 0 ≤ (n⁻¹ : ℝ))]
  exact mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans
    (sum_le_sum fun i _ => h n i)) (by positivity)

theorem auxiliary_injective {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (P : E →ₗ[ℝ] E) (U : Submodule ℝ E) {r : ℝ} (hr : r < 1)
    (small : ∀ u ∈ U, ‖P u‖ ≤ r*‖u‖) :
    Set.InjOn (fun x => x-P x) (↑U : Set E) := by
  intro x hx y hy h
  change x-P x = y-P y at h
  have eq : x-y = P (x-y) := by
    rw [map_sub]
    calc
      _ = (x-P x) - (y-P y) + (P x-P y) := by abel
      _ = _ := by rw [h,sub_self,zero_add]
  by_contra hn
  have hp := norm_pos_iff.mpr (sub_ne_zero.mpr hn)
  have he := small (x-y) (U.sub_mem hx hy)
  rw [←eq] at he
  nlinarith

end Teach
#print axioms Teach.dwell
#print axioms Teach.triangular
#print axioms Teach.auxiliary_injective
