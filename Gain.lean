import Mathlib
noncomputable section
open Finset
namespace Teach

def opt (K g : ℝ) := max g (2*K/(K+1))
def varBound (K a : ℝ) := (a-1)*(K-a)

lemma opt_range {K g : ℝ} (hg : 1 ≤ g) (hk : g ≤ K) :
    g ≤ opt K g ∧ opt K g ≤ K := by
  refine ⟨le_max_left _ _,max_le hk ?_⟩
  rw [div_le_iff₀ (by linarith)]
  nlinarith

-- Spectral weights for the Rayleigh quotient. b is squared norm of the perpendicular part.
theorem variance {I : Type} [Fintype I] (w l : I → ℝ) (K a b : ℝ)
    (hw : ∀ i, 0 ≤ w i) (lo : ∀ i, 1 ≤ l i) (hi : ∀ i, l i ≤ K)
    (norm : ∑ i, w i = 1) (mean : ∑ i, w i*l i = a)
    (second : ∑ i, w i*(l i)^2 = a^2+b) : b ≤ varBound K a := by
  have e : (∑ i, w i*(l i)^2) ≤ ∑ i, ((K+1)*(w i*l i)-K*w i) := by
    apply sum_le_sum
    intro i _
    nlinarith [mul_nonneg (hw i) (mul_nonneg (sub_nonneg.mpr (lo i)) (sub_nonneg.mpr (hi i)))]
  rw [second,sum_sub_distrib,←mul_sum,←mul_sum,mean,norm] at e
  unfold varBound
  nlinarith

theorem turn {K g a b : ℝ} (hg : 1 ≤ g) (ha : g ≤ a) (hk : a ≤ K)
    (bound : b ≤ varBound K a) :
    b / a^2 ≤ varBound K (opt K g) / (opt K g)^2 := by
  let p := opt K g
  have le := opt_range hg (ha.trans hk)
  have pp : 0 < p := lt_of_lt_of_le (by linarith : 0 < g) le.1
  have ap : 0 < a := by linarith
  have kp : 0 < K+1 := by linarith
  have hp : 2*K ≤ (K+1)*p := by
    rw [mul_comm (K+1) p]
    exact (div_le_iff₀ kp).mp (le_max_right _ _)
  have e : 0 ≤ (a-p)*((K+1)*a*p-K*(a+p)) := by
    by_cases h : p ≤ a
    · apply mul_nonneg (by linarith)
      nlinarith [mul_le_mul_of_nonneg_right hp ap.le,
        mul_nonneg (show 0 ≤ K by linarith) (sub_nonneg.mpr h)]
    · have eq : p = 2*K/(K+1) := max_eq_right (by
        change ¬ max g (2*K/(K+1)) ≤ a at h
        exact le_of_not_ge fun hh => h (max_le ha (hh.trans ha)))
      have ep := (eq_div_iff kp.ne').mp eq
      apply mul_nonneg_of_nonpos_of_nonpos (by linarith)
      nlinarith [congrArg (fun z => a*z) ep,
        mul_nonneg (show 0 ≤ K by linarith) (show 0 ≤ p-a by linarith)]
  change _ ≤ varBound K p / p^2
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  apply (mul_le_mul_of_nonneg_right bound (sq_nonneg p)).trans
  unfold varBound
  nlinarith

-- Lower and upper spectral bounds on every constructed plane.
lemma psdPair {a b z : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hz : z^2 ≤ a*b)
    (x y : ℝ) : 0 ≤ a*x^2 + 2*z*x*y + b*y^2 := by
  by_cases h : a = 0
  · have h0 : z = 0 := by nlinarith
    rw [h,h0]
    nlinarith [mul_nonneg hb (sq_nonneg y)]
  apply nonneg_of_mul_nonneg_right _ (lt_of_le_of_ne ha (Ne.symm h))
  nlinarith [sq_nonneg (a*x+z*y),mul_le_mul_of_nonneg_right hz (sq_nonneg y)]

lemma plane {K a z : ℝ} (ha : 1 ≤ a) (hk : a ≤ K) (h : z^2 ≤ varBound K a)
    (x y : ℝ) :
    let q := a*x^2 + 2*z*x*y + (K+1-a)*y^2
    x^2+y^2 ≤ q ∧ q ≤ K*(x^2+y^2) := by
  dsimp
  constructor
  · nlinarith [psdPair (sub_nonneg.mpr ha) (sub_nonneg.mpr hk) h x y]
  · have h' : (-z)^2 ≤ (K-a)*(a-1) := by rw [neg_sq,mul_comm];exact h
    nlinarith [psdPair (sub_nonneg.mpr hk) (sub_nonneg.mpr ha) h' x y]

theorem gain {I : Type} [Fintype I] (x : I → ℝ) (r e : ℝ) (he : 0 < e)
    (hr : 0 ≤ r) (h : r^2 ≤ ∑ i, x i ^2) :
    r^2/(e+r) ≤ ∑ i, x i * (x i/(|x i|+e)) := by
  let q := Real.sqrt (∑ i, x i ^2)
  have sqe : q^2 = ∑ i, x i ^2 := Real.sq_sqrt (by positivity)
  have hq : 0 ≤ q := Real.sqrt_nonneg _
  have le : r ≤ q := by nlinarith
  calc
    _ ≤ q^2/(e+q) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [mul_nonneg (show 0 ≤ q^2-r^2 by nlinarith) he.le,
        mul_nonneg (mul_nonneg hr hq) (sub_nonneg.mpr le)]
    _ ≤ _ := by
      rw [sqe,sum_div]
      apply sum_le_sum
      intro i _
      have h1 := single_le_sum (f:=fun j => x j ^2) (fun j _ => sq_nonneg _) (mem_univ i)
      rw [← mul_div_assoc,←sq (x i)]
      apply div_le_div_of_nonneg_left (sq_nonneg _) (by positivity)
      nlinarith [sq_abs (x i),abs_nonneg (x i)]

-- In normalized coordinates the obstruction is a one-variable minimization.
-- c and s denote cosine and sine of the smallest principal angle.
def obstruction (c s t : ℝ) := max 0 (c-s*t) / Real.sqrt (1+t^2)

theorem decreasing {c s r t : ℝ} (hs : 0 ≤ s) (hr : 0 ≤ r) (h : r ≤ t) :
    obstruction c s t ≤ obstruction c s r := by
  unfold obstruction
  apply div_le_div₀
  · exact le_max_left _ _
  · exact max_le_max le_rfl (sub_le_sub_left (mul_le_mul_of_nonneg_left h hs) _)
  · positivity
  · exact Real.sqrt_le_sqrt (by nlinarith)

theorem frontier {K g c s : ℝ} (hg : 1 ≤ g) (hk : g ≤ K)
    (hc : 0 ≤ c) (hs : 0 ≤ s) :
    let p := opt K g
    let t := Real.sqrt (varBound K p / p^2)
    (∀ a b : ℝ, g ≤ a → a ≤ K → b ≤ varBound K a →
      obstruction c s t ≤ obstruction c s (Real.sqrt (b / a^2))) ∧
    ∃ z : ℝ, 0 ≤ z ∧ z^2 ≤ varBound K p ∧
        (c-s*(z/p))/Real.sqrt (1+(z/p)^2) = obstruction c s t := by
  intro p t
  have o := opt_range hg hk
  have hp : 1 ≤ p := hg.trans o.1
  have pp : 0 < p := by linarith
  have vb : 0 ≤ varBound K p := mul_nonneg (by linarith) (sub_nonneg.mpr o.2)
  have ht : 0 ≤ t := Real.sqrt_nonneg _
  have ts : t^2 = varBound K p / p^2 := Real.sq_sqrt (by positivity)
  constructor
  · exact fun a b h1 h2 h3 => decreasing hs (Real.sqrt_nonneg _) (Real.sqrt_le_sqrt (turn hg h1 h2 h3))
  · have pt : (p*t)^2 = varBound K p := by rw [mul_pow,ts];field_simp
    by_cases hb : s*t ≤ c
    · refine ⟨p*t,by positivity,pt.le,?_⟩
      rw [mul_div_cancel_left₀ _ pp.ne',obstruction,max_eq_right (sub_nonneg.mpr hb)]
    · have h : c < s*t := lt_of_not_ge hb
      have ps : 0 < s := by by_contra! hh; nlinarith
      have lp : c/s < t := (div_lt_iff₀ ps).mpr (by linarith)
      refine ⟨p*(c/s),by positivity,?_,?_⟩
      · rw [←pt]
        exact pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left lp.le pp.le) 2
      · rw [mul_div_cancel_left₀ _ pp.ne',mul_div_cancel₀ _ ps.ne',obstruction,max_eq_left (by linarith)]
        simp
end Teach
#print axioms Teach.frontier
#print axioms Teach.variance
#print axioms Teach.turn
#print axioms Teach.plane
#print axioms Teach.gain

namespace Teach
theorem twoLayer :
    let r : ℝ := 2
    let eta : ℝ := 1/4
    let target : ℝ := (1+eta)^2
    r * (1/r) = 1 ∧
    (target - r*(1/r+eta))^2 < (target - (1+eta))^2 ∧
    (target - (1+eta)*(1+eta))^2 < (target - (r+eta)*(1/r+eta))^2 := by
  norm_num

-- For L_h(z)=1-z+h*z^2/2, both initial values and initial gradients agree.
theorem indistinguishable :
    let loss := fun (h z : ℝ) => 1-z+h*z^2/2
    (∀ z, loss 1 z - loss 4 z = -3*z^2/2) ∧
    loss 1 (1/2) < loss 1 (1/4) ∧ loss 4 (1/4) < loss 4 (1/2) := by
  dsimp
  exact ⟨fun z => by ring,by norm_num,by norm_num⟩

theorem coupled (h : ℝ) (hh : 0 < h) (h1 : h < 1) :
    (1:ℝ) + (1-h)*0 = 1 ∧ (1-h)+(1-h)*(-h) < 1 := by
  constructor
  · ring
  · nlinarith

theorem carry (b : ℝ) (hb : 0 < b) (_h1 : b < 1) :
    b * ((1-b)*1) + (1-b)*(-b) = 0 ∧ -b ≠ 0 := by
  exact ⟨by ring,neg_ne_zero.mpr hb.ne'⟩
end Teach
#print axioms Teach.twoLayer
#print axioms Teach.indistinguishable
#print axioms Teach.coupled
#print axioms Teach.carry
