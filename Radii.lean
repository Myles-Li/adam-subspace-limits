import Mathlib
open Finset
noncomputable section
namespace Teach

lemma removePole (x y a b : ℝ) (hx : 0 < x) (hy : 0 < y) (ha : 0 ≤ a) :
    let z := b
    (z-a)/(1+y*a)/(1+x*a) =
      ((1+x*z)/(1+x*a)-(1+y*z)/(1+y*a))/(x-y) ∨ x = y := by
  by_cases h : x = y
  · exact Or.inr h
  left
  have hh := sub_ne_zero.mpr h
  field_simp
  ring

-- Distinct positive input radii divided by epsilon. Groups have distinct magnitudes.
theorem radii {J : Type} (A : Finset J) (b : J → ℝ) (hb : ∀ i, 0 ≤ b i)
    (inj : Function.Injective b) (R : Finset ℝ) (pos : ∀ t ∈ R, 0 < t)
    (many : A.card ≤ R.card) (w : J → ℝ)
    (van : ∀ t ∈ R, ∑ i ∈ A, w i / (1+t*b i) = 0) :
    ∀ i ∈ A, w i = 0 := by
  classical
  induction A using Finset.induction_on generalizing R w with
  | empty => simp
  | @insert j S hj ih =>
    rw [card_insert_of_notMem hj] at many
    obtain ⟨y,hy⟩ := card_pos.mp (show 0 < R.card by omega)
    let v := fun i => w i * ((b j-b i)/(1+y*b i))
    have zero : ∀ t ∈ R.erase y, ∑ i ∈ S, v i/(1+t*b i) = 0 := by
      intro t ht
      obtain ⟨ne,mem⟩ := mem_erase.mp ht
      have eq : ∑ i ∈ insert j S, v i/(1+t*b i) = 0 := by
        have h : ∀ i, v i/(1+t*b i) =
            ((1+t*b j)*(w i/(1+t*b i))-(1+y*b j)*(w i/(1+y*b i)))/(t-y) := by
          intro i
          dsimp [v]
          rw [mul_div_assoc,
            (removePole t y (b i) (b j) (pos t mem) (pos y hy) (hb i)).resolve_right ne]
          ring
        simp_rw [h]
        rw [← sum_div,sum_sub_distrib,←mul_sum,←mul_sum,van t mem,van y hy]
        simp
      rw [sum_insert hj] at eq
      simpa [v] using eq
    have good : ∀ i ∈ S, v i = 0 :=
      ih _ (fun t h => pos t (mem_erase.mp h).2)
        (by rw [card_erase_of_mem hy];omega) v zero
    have done : ∀ i ∈ S, w i = 0 := by
      intro i hi
      have hn : b j - b i ≠ 0 :=
        sub_ne_zero.mpr (fun he => hj ((inj he).symm ▸ hi))
      have hd : 0 < 1+y*b i := by have := pos y hy; have := hb i; positivity
      exact (mul_eq_zero.mp (good i hi)).resolve_right (div_ne_zero hn hd.ne')
    have eq := van y hy
    rw [sum_insert hj,sum_eq_zero (fun i hi => by rw [done i hi,zero_div]),add_zero] at eq
    have hd : 0 < 1+y*b j := by have := pos y hy; have := hb j; positivity
    exact fun i hi => (mem_insert.mp hi).elim
      (fun h => h.symm ▸ (div_eq_zero_iff.mp eq).resolve_right hd.ne') (done i)

theorem small {J : Type} [Fintype J] (u g : J → ℝ) (e : ℝ) (he : 0 < e)
    (zero : ∀ t : ℝ, 0 < t → ∑ i, u i * (t*g i / (|t*g i| + e)) = 0) :
    ∑ i, u i * g i = 0 := by
  let f := fun t : ℝ => ∑ i, u i * (g i / (|t*g i| + e))
  have hc : Continuous f := by
    unfold f
    apply continuous_finsetSum
    intro i _
    exact continuous_const.mul (continuous_const.div
      ((continuous_id.mul continuous_const).abs.add continuous_const) (by intro t; exact (add_pos_of_nonneg_of_pos (abs_nonneg _) he).ne'))
  have van : ∀ t : ℝ, 0 < t → f t = 0 := by
    intro t ht
    apply (mul_eq_zero.mp (show t*f t = 0 by
      unfold f
      rw [mul_sum,←zero t ht]
      apply sum_congr rfl
      intros
      ring)).resolve_left ht.ne'
  have eq : f 0 = 0 :=
    (closure_minimal (s := Set.Ioi (0:ℝ)) (t := {t : ℝ | f t = 0})
      (fun t ht => van t ht) (isClosed_eq hc continuous_const))
      (show (0:ℝ) ∈ closure (Set.Ioi (0:ℝ)) by simp)
  have h : (∑ i, u i*g i)/e = 0 := by
    simpa [f,sum_div,mul_div_assoc] using eq
  exact (div_eq_zero_iff.mp h).resolve_right he.ne'
end Teach
#print axioms Teach.radii
#print axioms Teach.small
