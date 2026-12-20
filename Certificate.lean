import Mathlib
open Filter Topology Finset
noncomputable section
namespace Teach

def sg (x : ℝ) : ℝ := if 0 < x then 1 else if x < 0 then -1 else 0

lemma stable (a b : ℝ) (h : a ≠ 0) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), sg (a + t*b) = sg a := by
  have lim : Tendsto (fun t : ℝ => a + t*b) (𝓝[>] 0) (𝓝 a) := by
    have hc : Continuous (fun t : ℝ => a + t*b) := by fun_prop
    have hv : Tendsto (fun t : ℝ => a + t*b) (𝓝[>] 0) (𝓝 (a + 0*b)) :=
      hc.continuousWithinAt.tendsto
    simpa only [zero_mul,add_zero] using hv
  rcases lt_or_gt_of_ne h with hl|hr
  · filter_upwards [lim.eventually (gt_mem_nhds hl)] with t ht
    change a + t*b < 0 at ht
    simp [sg,ht,hl,not_lt.mpr ht.le,not_lt.mpr hl.le]
  · filter_upwards [lim.eventually (lt_mem_nhds hr)] with t ht
    change 0 < a + t*b at ht
    simp [sg,ht,hr]

variable {E J : Type} [AddCommGroup E] [Module ℝ E]

lemma avoid (f : J → E →ₗ[ℝ] ℝ) (j : J) (s : Finset J)
    (sep : ∀ i ∈ s, ∃ x, f j x = 0 ∧ f i x ≠ 0) :
    ∃ x, f j x = 0 ∧ ∀ i ∈ s, f i x ≠ 0 := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨0,by simp,by simp⟩
  | @insert a s _ ih =>
    obtain ⟨x,hx,nx⟩ := ih (fun i hi => sep i (by simp [hi]))
    by_cases hh : f a x = 0
    · obtain ⟨y,hy,ny⟩ := sep a (by simp)
      have good : ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ i ∈ s, sg (f i x + t*f i y) = sg (f i x) :=
        (eventually_all_finset s).mpr (fun i hi => stable _ _ (nx i hi))
      obtain ⟨t,ht,h⟩ := (good.and self_mem_nhdsWithin).exists
      have tp : 0 < t := h
      refine ⟨x + t • y,by simp [hx,hy],?_⟩
      intro i hi
      rcases mem_insert.mp hi with rfl|hi
      · simp [hh,tp.ne',ny]
      · have hv := ht i hi
        simp only [map_add,map_smul,smul_eq_mul]
        intro e
        rw [e] at hv
        rcases lt_or_gt_of_ne (nx i hi) with hl|hr
        · simp [sg,hl,not_lt.mpr hl.le] at hv
        · simp [sg,hr] at hv
    · exact ⟨x,hx,by simpa using And.intro hh nx⟩

variable [Fintype J]

theorem crossings (f : J → E →ₗ[ℝ] ℝ)
    (nz : ∀ i, ∃ x, f i x ≠ 0)
    (sep : ∀ i j, i ≠ j → ∃ x, f j x = 0 ∧ f i x ≠ 0)
    (w : J → ℝ) :
    (∀ x : E, ∑ i, w i * sg (f i x) = 0) ↔ ∀ i, w i = 0 := by
  classical
  refine ⟨fun h j => ?_, fun hw x => by simp [hw]⟩
  obtain ⟨x,hx,ox⟩ := avoid f j (univ.erase j) (fun i hi => sep i j (mem_erase.mp hi).1)
  obtain ⟨y,hy⟩ := nz j
  have good : ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ i ∈ univ.erase j, sg (f i x + t*f i y) = sg (f i x) :=
    (eventually_all_finset _).mpr (fun i hi => stable _ _ (ox i hi))
  obtain ⟨t,ht,hp⟩ := (good.and self_mem_nhdsWithin).exists
  have tp : 0 < t := hp
  have hc := sub_eq_zero.mpr ((h (x + t • y)).trans (h x).symm)
  rw [← sum_sub_distrib, sum_eq_single j] at hc
  · simp only [map_add,map_smul,smul_eq_mul,hx,zero_add] at hc
    rcases lt_or_gt_of_ne (mul_ne_zero tp.ne' hy) with hl|hr
    · simpa [sg,hl,not_lt.mpr hl.le] using hc
    · simpa [sg,hr] using hc
  · intro i hi hij
    simp [ht i (mem_erase.mpr ⟨hij,hi⟩)]
  · simp

end Teach
#print axioms Teach.crossings
namespace Teach
variable {E J : Type} [AddCommGroup E] [Module ℝ E] [Fintype J]

-- Bias corrections may be included in the two nonnegative weight lists.
def step {T : Type} [Fintype T] (p q g : T → ℝ) (e : ℝ) : ℝ :=
    (∑ k, p k * g k) / (Real.sqrt (∑ k, q k * (g k)^2) + e)

lemma hom {T : Type} [Fintype T] (p q g : T → ℝ) (a : ℝ) (ha : 0 < a) :
    step p q (fun k => a*g k) 0 = step p q g 0 := by
  have h1 : (∑ k, p k * (a*g k)) = a * (∑ k, p k * g k) := by
    rw [Finset.mul_sum]
    exact sum_congr rfl fun i _ => by ring
  have h2 : (∑ k, q k * (a*g k)^2) = a^2 * (∑ k, q k * g k^2) := by
    rw [Finset.mul_sum]
    exact sum_congr rfl fun i _ => by ring
  unfold step
  rw [h1,h2,Real.sqrt_mul (sq_nonneg a),Real.sqrt_sq ha.le, add_zero, add_zero,
    mul_div_mul_left _ _ ha.ne']

lemma one (g : ℝ) :
    step (fun _ : Unit => 1) (fun _ => 1) (fun _ => g) 0 = sg g := by
  simp [step, Real.sqrt_sq_eq_abs]
  rcases lt_trichotomy 0 g with hp|hp|hp
  · simp [sg,hp,abs_of_pos hp,hp.ne']
  · simp [sg,← hp]
  · simp [sg,hp,not_lt.mpr hp.le,abs_of_neg hp,hp.ne]

-- Rows are pre-oriented. Zero rows are omitted. Each positive multiple is explicit.
theorem block_test {K : J → Type} [∀ i, Fintype (K i)]
    (f : J → E →ₗ[ℝ] ℝ) (a u : (i : J) → K i → ℝ)
    (pos : ∀ i k, 0 < a i k)
    (nz : ∀ i, ∃ x, f i x ≠ 0)
    (sep : ∀ i j, i ≠ j → ∃ x, f j x = 0 ∧ f i x ≠ 0) :
    (∀ (T : Type) [Fintype T] (p q : T → ℝ) (x : T → E),
      ∑ i, ∑ k, u i k * step p q (fun t => a i k * f i (x t)) 0 = 0)
      ↔ ∀ i, ∑ k, u i k = 0 := by
  constructor
  · intro h
    apply (crossings f nz sep (fun i => ∑ k, u i k)).mp
    intro y
    have H := h Unit (fun _ => 1) (fun _ => 1) (fun _ => y)
    simp_rw [show ∀ i k, step (fun _ : Unit => 1) (fun _ => 1)
        (fun _ => a i k * f i y) 0 = sg (f i y) from fun i k =>
        (hom _ _ (fun _ : Unit => f i y) _ (pos i k)).trans (one _),
        ← sum_mul] at H
    exact H
  · intro h T _ p q x
    apply sum_eq_zero
    intro i _
    simp_rw [show ∀ k, step p q (fun t => a i k * f i (x t)) 0 =
        step p q (fun t => f i (x t)) 0 from fun k =>
          hom p q (fun t => f i (x t)) _ (pos i k), ← sum_mul, h i, zero_mul]

end Teach
#print axioms Teach.block_test


open Finset Module
noncomputable section
namespace Teach

def width (x : ℝ) : ℕ := if 1 ≤ x then 1 else ⌊1/x⌋₊ + 1

lemma anti {x y : ℝ} (hx : 0 < x) (h : x ≤ y) : width y ≤ width x := by
  unfold width
  split_ifs with hy ha hb
  · exact le_rfl
  · omega
  · exact False.elim (hy (hb.trans h))
  · exact Nat.add_le_add_right (Nat.floor_mono (one_div_le_one_div_of_le hx h)) _

lemma critical {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (m : ℕ) :
    width s ≤ m ↔ 1 < m*s := by
  rw [width,ite_eq_right hs1.not_ge,Nat.add_one_le_iff,Nat.floor_lt (by positivity),div_lt_iff₀ hs]

variable {I J : Type} [Fintype I] [Fintype J]

-- The row map is an isometry in principal coordinates. The two quadratic
-- inequalities are the only spectral data used.
structure Compression (s : I → ℝ) (c : J → ℝ) where
  L : (I → ℝ) →ₗ[ℝ] (J → ℝ)
  iso : ∀ x, ∑ j, (L x j)^2 = ∑ i, (x i)^2
  dom : ∀ x, ∑ j, c j * (L x j)^2 ≤ ∑ i, s i * (x i)^2

variable {s : I → ℝ} {c : J → ℝ}
theorem compare (C : Compression s c) (S : Finset I) (T : Finset J) (a : ℝ)
    (low : ∀ i ∈ S, s i ≤ a) (high : ∀ j ∉ T, a < c j) : S.card ≤ T.card := by
  classical
  let ext : (S → ℝ) →ₗ[ℝ] (I → ℝ) :=
    { toFun := fun x i => if h : i ∈ S then x ⟨i,h⟩ else 0
      map_add' := by intro x y; ext i; by_cases hi : i ∈ S <;> simp [hi]
      map_smul' := by intro r x; ext i; by_cases hi : i ∈ S <;> simp [hi] }
  let res : (J → ℝ) →ₗ[ℝ] (T → ℝ) :=
    { toFun := fun y j => y j.val
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }
  let G := res.comp (C.L.comp ext)
  have hinj : Function.Injective G := by
    suffices ∀ z, G z = 0 → z = 0 from
      fun u v huv => sub_eq_zero.mp (this (u-v) (by rw [map_sub,huv,sub_self]))
    intro z hz
    let x := ext z
    have zero : ∀ j ∈ T, C.L x j = 0 := fun j hj => congrFun hz ⟨j,hj⟩
    have upper : (∑ i, s i * (x i)^2) ≤ a * ∑ i, (x i)^2 := by
      rw [mul_sum]
      apply sum_le_sum
      intro i _
      by_cases hi : i ∈ S
      · exact mul_le_mul_of_nonneg_right (low i hi) (sq_nonneg _)
      · simp [x,ext,hi]
    have vanish : ∀ j, C.L x j = 0 := by
      intro j
      by_contra hn
      have lower : a * (∑ j, (C.L x j)^2) < ∑ j, c j * (C.L x j)^2 := by
        rw [mul_sum]
        apply sum_lt_sum
        · intro k _
          by_cases hk : k ∈ T
          · simp [zero k hk]
          · exact mul_le_mul_of_nonneg_right (high k hk).le (sq_nonneg _)
        · exact ⟨j,mem_univ _,mul_lt_mul_of_pos_right
            (high j (fun hj => hn (zero j hj))) (sq_pos_of_ne_zero hn)⟩
      rw [C.iso] at lower
      exact (not_lt_of_ge ((C.dom x).trans upper)) lower
    have eq := C.iso x
    simp only [vanish,ne_eq,OfNat.ofNat_ne_zero,not_false_eq_true,zero_pow,sum_const_zero] at eq
    funext i
    have l := single_le_sum (f := fun k => x k ^ 2) (fun k _ => sq_nonneg _) (mem_univ i.val)
    rw [← eq] at l
    have z0 : x i.val = 0 := by nlinarith
    simpa [x,ext,i.property] using z0
  simpa only [Module.finrank_pi,Fintype.card_coe] using LinearMap.finrank_le_finrank_of_injective hinj

lemma layers (f : I → ℕ) (n : ℕ) (h : ∀ i, f i ≤ n) :
    ∑ i, f i = ∑ k ∈ range n, #{i | k < f i} := by
  classical
  simp_rw [card_filter]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [← card_filter]
  have eq : {k ∈ range n | k < f i} = range (f i) := by
    ext k; simp only [mem_filter,mem_range]
    exact ⟨And.right, fun l => ⟨l.trans_le (h i),l⟩⟩
  rw [eq,card_range]

theorem budget (C : Compression s c) (hc : ∀ j, 0 < c j)
    (m : J → ℕ) (hm : ∀ j, width (c j) ≤ m j) :
    (∀ i, 0 < s i) ∧ ∑ i, width (s i) ≤ ∑ j, m j := by
  classical
  have pos : ∀ i, 0 < s i := by
    intro i
    by_contra! he
    have h := compare C {i} ∅ 0 (by simpa) (fun j _ => hc j)
    simp at h
  refine ⟨pos,?_⟩
  let n := (∑ i, width (s i)) + ∑ j, m j
  rw [layers (fun i => width (s i)) n (fun i =>
    le_trans (single_le_sum (f:=fun i => width (s i)) (fun _ _ => Nat.zero_le _) (mem_univ i)) (Nat.le_add_right _ _)),
    layers m n (fun j => le_trans (single_le_sum (f:=m) (fun _ _ => Nat.zero_le _) (mem_univ j)) (Nat.le_add_left _ _))]
  apply sum_le_sum
  intro k _
  let S := univ.filter (fun i => k < width (s i))
  by_cases hn : S.Nonempty
  · obtain ⟨i,hi,hmax⟩ := exists_max_image S s hn
    apply compare C S _ (s i) hmax
    intro j hj
    by_contra! h
    exact hj (mem_filter.mpr ⟨mem_univ _,((mem_filter.mp hi).2.trans_le (anti (hc j) h)).trans_le (hm j)⟩)
  · have hh := not_nonempty_iff_eq_empty.mp hn
    change S.card ≤ _
    rw [hh,card_empty]
    exact Nat.zero_le _
end Teach
#print axioms Teach.budget
namespace Teach
open Finset

lemma build {s : ℝ} (hp : 0 < s) (hl : s ≤ 1) :
    ∃ a : Fin (width s) → ℝ, (∀ i, 0 < a i) ∧ ∑ i, (a i)^2 = 1 ∧
      (∑ i, a i)^2 = width s * s := by
  by_cases one : 1 ≤ s
  · have hw : width s = 1 := by simp [width,one]
    rw [hw]
    exact ⟨fun _ => 1,by simp,by simp,by simp [le_antisymm hl one]⟩
  have hs := lt_of_not_ge one
  have big := (critical hp hs (width s)).mp le_rfl
  generalize width s = m at *
  cases m with
  | zero => norm_num at big
  | succ n =>
    have hn : (0:ℝ) < n := by
      by_contra! e
      push_cast at big
      nlinarith
    let q := Real.sqrt (s / (n+1))
    let b := Real.sqrt ((1-s) / ((n+1)*n))
    have hq : q^2 = s / (n+1) := Real.sq_sqrt (by positivity)
    have hb : b^2 = (1-s) / ((n+1)*n) := Real.sq_sqrt (by positivity)
    have ha : 0 < q := Real.sqrt_pos.mpr (by positivity)
    have hn' : 0 ≤ b := Real.sqrt_nonneg _
    have hq' : q^2 * (n+1) = s := (eq_div_iff (by positivity)).mp hq
    have hb' : b^2 * ((n+1)*n) = 1-s := (eq_div_iff (by positivity)).mp hb
    have hpos : b < q := by
      have hsq : b^2 < q^2 := by
        rw [hb,hq,div_lt_div_iff₀ (by positivity) (by positivity)]
        push_cast at big
        nlinarith [mul_pos (show (0:ℝ) < n+1 by positivity) (sub_pos.mpr big)]
      nlinarith
    refine ⟨Fin.cons (q + n*b) (fun _ => q-b),?_,?_,?_⟩
    · intro i
      cases i using Fin.cases with
      | zero => simp; positivity
      | succ i => simpa using sub_pos.mpr hpos
    · simp [Fin.sum_univ_succ]
      nlinarith
    · simp [Fin.sum_univ_succ]
      nlinarith [congrArg (fun z : ℝ => ((n:ℝ)+1)*z) hq']

lemma blockWidth {m : ℕ} (a : Fin m → ℝ) (ha : ∀ i, 0 < a i)
    (hn : ∑ i, a i ^ 2 = 1) :
    0 < (∑ i, a i)^2 / m ∧ width ((∑ i, a i)^2 / m) ≤ m := by
  cases m with
  | zero => simp at hn
  | succ n =>
    have hp := sum_pos (s := univ) (f := a) (fun i _ => ha i) univ_nonempty
    have h : 0 < (∑ i, a i)^2 / ((n+1:ℕ):ℝ) := by positivity
    refine ⟨h,?_⟩
    by_cases hc : 1 ≤ (∑ i, a i)^2 / ((n+1:ℕ):ℝ)
    · rw [width,ite_eq_left hc];omega
    rw [critical h (not_le.mp hc), mul_div_cancel₀ _ (by positivity)]
    cases n with
    | zero =>
      have h1 : (∑ i, a i)^2 = 1 := by simpa [Fin.sum_univ_succ] using hn
      rw [h1] at hc
      norm_num at hc
    | succ k =>
      rw [← hn, sq (∑ i, a i),mul_sum]
      apply sum_lt_sum_of_nonempty univ_nonempty
      intro i _
      rw [sq]
      obtain ⟨j,hj⟩ := exists_ne i
      exact mul_lt_mul_of_pos_right
        (single_lt_sum hj (mem_univ _) (mem_univ _) (ha j) (fun l _ _ => (ha l).le)) (ha i)

lemma energy {m : ℕ} (a u : Fin m → ℝ) (x : ℝ) (hp : 0 < m)
    (hu : ∑ i, u i = 0) :
    (∑ i, a i)^2 / m * x^2 ≤ ∑ i, (a i*x - u i)^2 := by
  have h := sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin m)) (fun _ => (1:ℝ)) (fun i => a i*x-u i)
  simp only [one_mul,one_pow,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one,
    sum_sub_distrib,←sum_mul,hu,sub_zero,mul_pow] at h
  rw [div_mul_eq_mul_div,div_le_iff₀ (by positivity),mul_comm (∑ i, (a i*x - u i)^2)]
  exact h
end Teach
#print axioms Teach.build
#print axioms Teach.blockWidth
#print axioms Teach.energy
namespace Teach
open Finset
variable {I : Type} [Fintype I]

-- Principal coordinates for V. Old x is the projection of V x on the old space.
-- Only its range needs testing in a minimal pair. An arbitrary old complement
-- is dealt with in the geometric realization in the paper.
structure Frame (s : I → ℝ) (J : Type) [Fintype J] where
  m : J → ℕ
  a : (j : J) → Fin (m j) → ℝ
  pos : ∀ j k, 0 < a j k
  unit : ∀ j, ∑ k, (a j k)^2 = 1
  L : (I → ℝ) →ₗ[ℝ] (J → ℝ)
  iso : ∀ x, ∑ j, (L x j)^2 = ∑ i, (x i)^2
  nz : ∀ j, ∃ x, L x j ≠ 0
  sep : ∀ i j, i ≠ j → ∃ x, L x j = 0 ∧ L x i ≠ 0
  old : (I → ℝ) → (j : J) → Fin (m j) → ℝ
  perp : ∀ x y, ∑ j, ∑ k, (a j k * L x j - old x j k)*old y j k = 0
  loss : ∀ x, ∑ j, ∑ k, (a j k * L x j - old x j k)^2 = ∑ i, s i * (x i)^2

variable {s : I → ℝ} {J : Type} [Fintype J]
def Protected (F : Frame s J) : Prop :=
  ∀ (z : I → ℝ) (T : Type) [Fintype T] (p q : T → ℝ) (x : T → I → ℝ),
    ∑ j, ∑ k, F.old z j k * step p q (fun t => F.a j k * F.L (x t) j) 0 = 0

theorem iff_sum (F : Frame s J) : Protected F ↔ ∀ z j, ∑ k, F.old z j k = 0 :=
  forall_congr' (fun z => block_test (fun j => (LinearMap.proj j).comp F.L)
    F.a (F.old z) F.pos F.nz F.sep)

theorem necessary (F : Frame s J) (h : Protected F) :
    (∀ i, 0 < s i) ∧ ∑ i, width (s i) ≤ ∑ j, F.m j := by
  let c := fun j => (∑ k, F.a j k)^2 / F.m j
  have hw : ∀ j, 0 < c j ∧ width (c j) ≤ F.m j := fun j =>
    blockWidth (F.a j) (F.pos j) (F.unit j)
  have hm : ∀ j, 0 < F.m j := by
    intro j
    by_contra! he
    have hz := (hw j).1
    simp [c,Nat.eq_zero_of_le_zero he] at hz
  have H : Compression s c := {
    L := F.L
    iso := F.iso
    dom := by
      intro x
      rw [← F.loss x]
      exact sum_le_sum (fun j _ => energy _ _ _ (hm j) ((iff_sum F).mp h x j)) }
  exact budget H (fun j => (hw j).1) F.m (fun j => (hw j).2)

lemma center {m : ℕ} (a : Fin m → ℝ) (hm : 0 < m) (x : ℝ) :
    ∑ k, (a k * x - (∑ i, a i)/m * x) = 0 := by
  rw [sum_sub_distrib,← sum_mul,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,
      ← mul_assoc,mul_div_cancel₀ _ (by positivity),sub_self]

theorem sufficient (hp : ∀ i, 0 < s i) (hl : ∀ i, s i ≤ 1) :
    ∃ F : Frame s I, Protected F ∧ F.m = fun i => width (s i) := by
  classical
  choose a pos unit formula using fun i => build (hp i) (hl i)
  let m := fun i => width (s i)
  have hm : ∀ i, 0 < m i := by
    intro i
    unfold m width
    split <;> omega
  let mu := fun i => (∑ k, a i k)/(m i : ℝ)
  let old := fun (x : I → ℝ) i k => a i k * x i - mu i * x i
  have cancel : ∀ x i, ∑ k, old x i k = 0 := fun x i => center (a i) (hm i) (x i)
  let F : Frame s I := {
    m := m
    a := a
    pos := pos
    unit := unit
    L := LinearMap.id
    iso := fun _ => rfl
    nz := fun j => ⟨fun _ => 1,one_ne_zero⟩
    sep := fun i j hij => ⟨fun k => if k = i then 1 else 0, by simp [Ne.symm hij],by simp⟩
    old := old
    perp := by
      intro x y
      apply sum_eq_zero
      intro i _
      change ∑ k, (a i k*x i - (a i k*x i - mu i*x i))*old y i k = 0
      simp_rw [sub_sub_cancel,←mul_sum,cancel, mul_zero]
    loss := by
      intro x
      apply sum_congr rfl
      intro i _
      change ∑ k : Fin (m i), (a i k*x i - (a i k*x i - mu i*x i))^2 = _
      simp only [sub_sub_cancel,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mu,mul_pow,div_pow]
      have h : (∑ k, a i k)^2 = m i * s i := formula i
      rw [h]
      have hp' := hm i
      field_simp }
  exact ⟨F,(iff_sum F).mpr cancel,rfl⟩

theorem criterion (s : I → ℝ) (hl : ∀ i, s i ≤ 1) (d : ℕ) :
    (∃ (K : Type) (_inst : Fintype K) (F : Frame s K), Protected F ∧ ∑ j, F.m j ≤ d) ↔
      (∀ i, 0 < s i) ∧ ∑ i, width (s i) ≤ d := by
  constructor
  · rintro ⟨K,inst,F,h,cap⟩
    exact ⟨(necessary F h).1,(necessary F h).2.trans cap⟩
  · rintro ⟨p,cap⟩
    obtain ⟨F,h,r⟩ := sufficient p hl
    exact ⟨I,inferInstance,F,h,by rw [r];exact cap⟩
end Teach
#print axioms Teach.criterion
namespace Teach
open Finset
variable {I D J : Type} [Fintype I] [Fintype D] [Fintype J]

omit [Fintype I] in
lemma factor (f g : (I → ℝ) →ₗ[ℝ] ℝ) (y : I → ℝ) (hy : g y = 1)
    (h : ∀ x, g x = 0 → f x = 0) (x : I → ℝ) : f x = f y * g x := by
  have v := h (x - g x • y) (by simp [hy])
  simpa [sub_eq_zero,mul_comm] using v

lemma signProd {a : ℝ} (h : a ≠ 0) (x : ℝ) : sg (a*x) = sg a * sg x := by
  rcases lt_or_gt_of_ne h with ha|ha <;> rcases lt_trichotomy x 0 with hx|hx|hx <;>
    unfold sg <;> split_ifs <;> nlinarith

lemma squareSign {a : ℝ} (h : a ≠ 0) (b : ℝ) : (sg a*b)^2 = b^2 := by
  rcases lt_or_gt_of_ne h with ha|ha
  · simp [sg,ha,not_lt.mpr ha.le]
  · simp [sg,ha]

lemma classCost (v : D → ℝ) (hn : ∀ i, v i ≠ 0) (hex : Nonempty D) :
    let n := Real.sqrt (∑ i, v i ^ 2)
    let c := (∑ i, |v i| / n)^2 / Fintype.card D
    0 < n ∧ 0 < c ∧ width c ≤ Fintype.card D := by
  intro n c
  have hp : 0 < n := Real.sqrt_pos.mpr (sum_pos (fun i _ => sq_pos_of_ne_zero (hn i)) univ_nonempty)
  let e := (Fintype.equivFin D).symm
  let a := fun i => |v i| / n
  have unit : ∑ i, (a i)^2 = 1 := by
    simp only [a,div_pow,sq_abs,←sum_div]
    have h : n^2 = ∑ i, v i ^ 2 := Real.sq_sqrt (by positivity)
    rw [←h,div_self (by positivity)]
  have hw := blockWidth (fun k => a (e k)) (fun k => div_pos (abs_pos.mpr (hn _)) hp)
    (by rw [e.sum_comp (fun i => a i ^ 2)];exact unit)
  rw [e.sum_comp a] at hw
  exact ⟨hp,hw⟩

lemma classEnergy (v u : D → ℝ) (hn : ∀ i, v i ≠ 0) (hex : Nonempty D)
    (h : ∑ i, u i * sg (v i) = 0) (x : ℝ) :
    let n := Real.sqrt (∑ i, v i ^ 2)
    (∑ i, |v i| / n)^2 / Fintype.card D * (n*x)^2 ≤ ∑ i, (v i*x-u i)^2 := by
  intro n
  have hp : 0 < n := (classCost v hn hex).1
  have hc := sum_mul_sq_le_sq_mul_sq univ (fun i => sg (v i)) (fun i => v i*x-u i)
  have he : ∀ i, sg (v i)*(v i*x-u i) = |v i| * x-u i*sg (v i) := by
    intro i
    rcases lt_or_gt_of_ne (hn i) with hi|hi
    · simp [sg,hi,not_lt.mpr hi.le,abs_of_neg hi];ring
    · simp [sg,hi,abs_of_pos hi]
  have hsq : ∀ i, (sg (v i))^2 = 1 := fun i => by simpa using squareSign (hn i) 1
  simp_rw [he,hsq] at hc
  rw [sum_sub_distrib,h,sub_zero,←sum_mul,sum_const,card_univ,nsmul_eq_mul,mul_one] at hc
  rw [←sum_div,div_mul_eq_mul_div,div_le_iff₀ (by positivity),mul_comm (∑ i, (v i*x-u i)^2)]
  convert hc using 1
  field_simp

-- No grouping is assumed. The old residual energy is allowed to decrease on deleting zero rows.
theorem ungrouped (s : I → ℝ) (f : D → (I → ℝ) →ₗ[ℝ] ℝ)
    (nz : ∀ i, f i ≠ 0) (P : (I → ℝ) → D → ℝ)
    (iso : ∀ x, ∑ i, (f i x)^2 = ∑ j, (x j)^2)
    (loss : ∀ x, ∑ i, (f i x-P x i)^2 ≤ ∑ j, s j*(x j)^2)
    (safe : ∀ z x, ∑ i, P z i * sg (f i x) = 0) :
    (∀ i, 0 < s i) ∧ ∑ i, width (s i) ≤ Fintype.card D := by
  classical
  let key := fun i => LinearMap.ker (f i)
  let C := Set.range key
  let q : D → C := Set.rangeFactorization key
  have surj : Function.Surjective q := Set.rangeFactorization_surjective
  let _ : Fintype C := Fintype.ofSurjective q Set.rangeFactorization_surjective
  obtain ⟨rep,hr⟩ := Classical.axiomOfChoice surj
  let g := fun j => f (rep j)
  have ker : ∀ i j, q i = j → (f i).ker = (g j).ker :=
    fun i j h => congrArg Subtype.val (h.trans (hr j).symm)
  have wit : ∀ j, ∃ y, g j y = 1 := by
    intro j
    obtain ⟨x,hx⟩ : ∃ x, g j x ≠ 0 := by
      by_contra! h
      exact nz (rep j) (LinearMap.ext h)
    exact ⟨(g j x)⁻¹ • x,by simp [hx]⟩
  choose y hy using wit
  have sep : ∀ i j, i ≠ j → ∃ x, g j x = 0 ∧ g i x ≠ 0 := by
    intro i j hij
    by_contra! h
    have e := factor (g i) (g j) (y j) (hy j) h
    have hne : g i (y j) ≠ 0 := by
      intro he
      have he' := e (y i)
      rw [he,zero_mul,hy] at he'
      norm_num at he'
    have eq : q (rep i) = q (rep j) := by
      apply Subtype.ext
      change (g i).ker = (g j).ker
      ext x
      simp only [LinearMap.mem_ker,e x,mul_eq_zero,hne,false_or]
    exact hij ((hr i).symm.trans (eq.trans (hr j)))
  let K := fun j => {i // q i = j}
  have ne : ∀ j, Nonempty (K j) := fun j => ⟨⟨rep j,hr j⟩⟩
  let v := fun j (i : K j) => f i.val (y j)
  have non : ∀ j (i : K j), v j i ≠ 0 := by
    intro j i h
    have hh : y j ∈ (f i.val).ker := h
    rw [ker _ _ i.property,LinearMap.mem_ker,hy] at hh
    exact one_ne_zero hh
  have fac : ∀ j (i : K j) x, f i.val x = v j i * g j x := by
    intro j i
    apply factor _ _ _ (hy j)
    intro x hx
    rw [←LinearMap.mem_ker,ker _ _ i.property]
    exact hx
  let n := fun j => Real.sqrt (∑ i, (v j i)^2)
  let c := fun j => (∑ i, |v j i| / n j)^2 / Fintype.card (K j)
  let L : (I → ℝ) →ₗ[ℝ] (C → ℝ) := LinearMap.pi (fun j => n j • g j)
  have block : ∀ z j, ∑ i : K j, P z i.val * sg (v j i) = 0 := by
    intro z
    apply (crossings g (fun j => ⟨y j,by rw [hy];exact one_ne_zero⟩) sep
      (fun j => ∑ i : K j, P z i.val * sg (v j i))).mp
    intro x
    rw [←safe z x,←Fintype.sum_fiberwise q]
    apply sum_congr rfl
    intro j _
    rw [sum_mul]
    apply sum_congr rfl
    intro i _
    rw [fac j i,signProd (non j i),mul_assoc]
  have H : Compression s c := {
    L := L
    iso := by
      intro x
      rw [←iso x,←Fintype.sum_fiberwise q]
      apply sum_congr rfl
      intro j _
      change (n j * g j x)^2 = ∑ i : K j, (f i.val x)^2
      simp_rw [fac j _ x,mul_pow,←sum_mul]
      rw [show (n j)^2 = ∑ i, (v j i)^2 by exact Real.sq_sqrt (by positivity)]
    dom := by
      intro x
      apply le_trans _ (loss x)
      rw [←Fintype.sum_fiberwise q]
      apply sum_le_sum
      intro j _
      have e := classEnergy (v j) (fun i => P x i.val) (non j) (ne j) (block x j) (g j x)
      simp_rw [fac j _ x]
      exact e }
  have hw := fun j => (classCost (v j) (non j) (ne j)).2
  have ans := budget H (fun j => (hw j).1) (fun j => Fintype.card (K j)) (fun j => (hw j).2)
  have count := Fintype.card_congr (Equiv.sigmaFiberEquiv q)
  rw [Fintype.card_sigma] at count
  rw [← count]
  exact ans
end Teach
#print axioms Teach.ungrouped
namespace Teach
open Finset
variable {I D : Type} [Fintype I] [Fintype D]

theorem raw_lower (s : I → ℝ) (f : D → (I → ℝ) →ₗ[ℝ] ℝ)
    (P : (I → ℝ) → D → ℝ)
    (iso : ∀ x, ∑ i, (f i x)^2 = ∑ j, (x j)^2)
    (loss : ∀ x, ∑ i, (f i x-P x i)^2 = ∑ j, s j*(x j)^2)
    (safe : ∀ z x, ∑ i, P z i * sg (f i x) = 0) :
    (∀ i, 0 < s i) ∧ ∑ i, width (s i) ≤ Fintype.card D := by
  classical
  let A := {i // f i ≠ 0}
  have h := ungrouped (D := A) s (fun i => f i.val) (fun i => i.property)
    (fun x i => P x i.val)
  have iso' : ∀ x, ∑ i : A, (f i.val x)^2 = ∑ j, (x j)^2 := by
    intro x
    rw [←iso x,← Fintype.sum_subtype_add_sum_subtype (fun i => f i ≠ 0)]
    have hz : ∑ i : {i // ¬f i ≠ 0}, (f i.val x)^2 = 0 := by
      exact sum_eq_zero fun i _ => by simp [not_not.mp i.property]
    rw [hz,add_zero]
  have loss' : ∀ x, ∑ i : A, (f i.val x-P x i.val)^2 ≤ ∑ j, s j*(x j)^2 := by
    intro x
    rw [←loss x,← Fintype.sum_subtype_add_sum_subtype (fun i => f i ≠ 0)]
    exact le_add_of_nonneg_right (sum_nonneg (fun i _ => sq_nonneg _))
  have safe' : ∀ z x, ∑ i : A, P z i.val * sg (f i.val x) = 0 := by
    intro z x
    have hv := safe z x
    rw [←Fintype.sum_subtype_add_sum_subtype (fun i => f i ≠ 0)] at hv
    have hz : ∑ i : {i // ¬f i ≠ 0}, P z i.val * sg (f i.val x) = 0 := by
      exact sum_eq_zero fun i _ => by simp [not_not.mp i.property,sg]
    rw [hz,add_zero] at hv
    exact hv
  obtain ⟨p,b⟩ := h iso' loss' safe'
  exact ⟨p,b.trans (Fintype.card_le_of_injective (fun i : A => i.val) Subtype.val_injective)⟩

-- Arbitrary ambient coordinates. P is forced to be projection onto the span
-- of its range by the orthogonality identity. No assumption on the grouping.
def Realizes (s : I → ℝ) (f : D → (I → ℝ) →ₗ[ℝ] ℝ)
    (P : (I → ℝ) → D → ℝ) : Prop :=
  (∀ x, ∑ i, (f i x)^2 = ∑ j, (x j)^2) ∧
  (∀ x z, ∑ i, (f i x-P x i)*P z i = 0) ∧
  (∀ x, ∑ i, (f i x-P x i)^2 = ∑ j, s j*(x j)^2) ∧
  ∀ (z : I → ℝ) (T : Type) [Fintype T] (p q : T → ℝ) (x : T → I → ℝ),
    ∑ i, P z i * step p q (fun t => f i (x t)) 0 = 0

theorem principal_criterion (s : I → ℝ) (hl : ∀ i, s i ≤ 1) (d : ℕ) :
    (∃ (D : Type) (_inst : Fintype D) (f : D → (I → ℝ) →ₗ[ℝ] ℝ)
        (P : (I → ℝ) → D → ℝ), Fintype.card D ≤ d ∧ Realizes s f P) ↔
    (∀ i, 0 < s i) ∧ ∑ i, width (s i) ≤ d := by
  constructor
  · rintro ⟨D,inst,f,P,hd,hi,_,hloss,hs⟩
    have he : ∀ z x, ∑ i, P z i * sg (f i x) = 0 := by
      intro z x
      have hv := hs z Unit (fun _ => 1) (fun _ => 1) (fun _ => x)
      simp_rw [one] at hv
      exact hv
    obtain ⟨hp,hb⟩ := raw_lower s f P hi hloss he
    exact ⟨hp,hb.trans hd⟩
  · rintro ⟨hp,hd⟩
    obtain ⟨F,hf,hm⟩ := sufficient hp hl
    let D := (i : I) × Fin (F.m i)
    let f : D → (I → ℝ) →ₗ[ℝ] ℝ :=
      fun j => F.a j.1 j.2 • ((LinearMap.proj j.1).comp F.L)
    let P := fun (x : I → ℝ) (j : D) => F.old x j.1 j.2
    refine ⟨D,inferInstance,f,P,?_,?_,?_,?_,?_⟩
    · simp only [D,Fintype.card_sigma,Fintype.card_fin,hm]
      exact hd
    · intro x
      rw [Fintype.sum_sigma,← F.iso x]
      apply sum_congr rfl
      intro j _
      change ∑ k, (F.a j k * F.L x j)^2 = (F.L x j)^2
      simp_rw [mul_pow,←sum_mul,F.unit,one_mul]
    · intro x z
      rw [Fintype.sum_sigma]
      exact F.perp x z
    · intro x
      rw [Fintype.sum_sigma]
      exact F.loss x
    · intro z T inst p q x
      rw [Fintype.sum_sigma]
      exact hf z T p q x
end Teach
#print axioms Teach.principal_criterion
