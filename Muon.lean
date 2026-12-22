import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Real.Sqrt

/- Exact real arithmetic. All scalars are shared between the two frames.
   Each ns round is the finite quintic used by Muon, without casting. -/
noncomputable section
open Matrix
namespace MuonCheck

variable {m n p : Type} [Fintype m] [Fintype n] [Fintype p]
  [DecidableEq m] [DecidableEq n] [DecidableEq p]

def rot (U : Matrix m m ℝ) (V : Matrix n n ℝ) (X : Matrix m n ℝ) :=
  U * X * Vᵀ

variable (U : Matrix m m ℝ) (V : Matrix n n ℝ) (T : Matrix p p ℝ)

omit [DecidableEq m] [DecidableEq p] in
lemma rot_mul (hv : Vᵀ * V = 1) (X : Matrix m n ℝ) (Y : Matrix n p ℝ) :
    rot U V X * rot V T Y = rot U T (X * Y) := by
  unfold rot
  simp only [Matrix.mul_assoc, ← Matrix.mul_assoc Vᵀ V, hv, Matrix.one_mul]

omit [DecidableEq m] [DecidableEq n] in
lemma rot_trans (X : Matrix m n ℝ) : (rot U V X)ᵀ = rot V U Xᵀ := by
  simp only [rot, transpose_mul, transpose_transpose, Matrix.mul_assoc]

omit [DecidableEq m] [DecidableEq n] in
lemma rot_sum (X Y : Matrix m n ℝ) :
    rot U V (X+Y) = rot U V X + rot U V Y := by
  simp only [rot, Matrix.mul_add, Matrix.add_mul]

omit [DecidableEq m] [DecidableEq n] in
lemma rot_scale (a : ℝ) (X : Matrix m n ℝ) :
    rot U V (a • X) = a • rot U V X := by
  simp only [rot, Matrix.mul_smul, Matrix.smul_mul]

lemma undo (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1) (X : Matrix m n ℝ) :
    Uᵀ * rot U V X * V = X := by
  simp only [rot, Matrix.mul_assoc, ← Matrix.mul_assoc Uᵀ U, hv, hu, Matrix.one_mul, Matrix.mul_one]

def normF (X : Matrix m n ℝ) := Real.sqrt (Matrix.trace (X * Xᵀ))

lemma norm_rot (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1) (X : Matrix m n ℝ) :
    normF (rot U V X) = normF X := by
  unfold normF
  rw [rot_trans, rot_mul U V U hv]
  unfold rot
  rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, hu, Matrix.one_mul]

def round5 (a b c : ℝ) (X : Matrix m n ℝ) :=
  a • X + (b • (X * Xᵀ) + c • ((X * Xᵀ) * (X * Xᵀ))) * X

lemma round_rot (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1)
    (a b c : ℝ) (X : Matrix m n ℝ) :
    round5 a b c (rot U V X) = rot U V (round5 a b c X) := by
  unfold round5
  rw [rot_trans, rot_mul U V U hv, rot_mul U U U hu, ← rot_scale, ← rot_scale,
    ← rot_scale, ← rot_sum, rot_mul U U V hu, rot_sum]

def ns (a b c e : ℝ) (X : Matrix m n ℝ) : ℕ → Matrix m n ℝ
  | 0 => (normF X + e)⁻¹ • X
  | k+1 => round5 a b c (ns a b c e X k)

theorem ns_rot (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1)
    (a b c e : ℝ) (X : Matrix m n ℝ) (k : ℕ) :
    ns a b c e (rot U V X) k = rot U V (ns a b c e X k) := by
  induction k with
  | zero => simp only [ns, norm_rot U V hu hv, rot_scale]
  | succ k ih => rw [ns, ns, ih, round_rot U V hu hv]

def direction (tall : Bool) (e : ℝ) (k : ℕ) (X : Matrix m n ℝ) :=
  if tall then (ns 3.4445 (-4.775) 2.0315 e Xᵀ k)ᵀ
  else ns 3.4445 (-4.775) 2.0315 e X k

theorem dir_rot (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1)
    (tall : Bool) (e : ℝ) (k : ℕ) (X : Matrix m n ℝ) :
    direction tall e k (rot U V X) = rot U V (direction tall e k X) := by
  cases tall <;> simp only [direction, Bool.false_eq_true, ite_false, ite_true,
    rot_trans, ns_rot U V hu hv, ns_rot V U hv hu]


structure Config where
  tall : Bool
  nesterov : Bool
  eps : ℝ
  steps : ℕ
  beta : ℝ
  rate : ℝ
  decay : ℝ
  scale : ℝ

abbrev State (m n : Type) := Matrix m n ℝ × Matrix m n ℝ

def frame (s : State m n) : State m n := (rot U V s.1, rot U V s.2)

def mix (b : ℝ) (X Y : Matrix m n ℝ) := b • X + (1-b) • Y

omit [DecidableEq m] [DecidableEq n] in
lemma mix_rot (b : ℝ) (X Y : Matrix m n ℝ) :
    mix b (rot U V X) (rot U V Y) = rot U V (mix b X Y) := by
  rw [mix, mix, rot_sum, rot_scale, rot_scale]

def update (c : Config) (s : State m n) (G : Matrix m n ℝ) : State m n :=
  let buf := mix c.beta s.2 G
  let raw := if c.nesterov then mix c.beta buf G else buf
  ((1-c.rate*c.decay) • s.1 + (-c.rate*c.scale) •
    direction c.tall c.eps c.steps raw, buf)

theorem update_rot (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1)
    (c : Config) (s : State m n) (G : Matrix m n ℝ) :
    update c (frame U V s) (rot U V G) = frame U V (update c s G) := by
  by_cases h : c.nesterov = true <;>
    simp only [frame, update, mix_rot, h, Bool.false_eq_true, ite_true, ite_false, dir_rot U V hu hv, rot_sum, rot_scale]

def run : State m n → List (Config × Matrix m n ℝ) → State m n
  | s, [] => s
  | s, (c,g) :: gs => run (update c s g) gs

theorem history_rot (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1)
    (s : State m n) (gs : List (Config × Matrix m n ℝ)) :
    run (frame U V s) (gs.map fun z => (z.1, rot U V z.2)) = frame U V (run s gs) := by
  induction gs generalizing s with
  | nil => rfl
  | cons h tail ih =>
    rcases h with ⟨c,g⟩
    rw [List.map_cons, run, update_rot U V hu hv, run, ih]

theorem identical_back (hu : Uᵀ * U = 1) (hv : Vᵀ * V = 1)
    (s : State m n) (gs : List (Config × Matrix m n ℝ)) :
    Uᵀ * (run (frame U V s) (gs.map fun z => (z.1, rot U V z.2))).1 * V = (run s gs).1 := by
  rw [history_rot U V hu hv]
  exact undo U V hu hv _

-- Two adjacent matrices B and A, with gradients D Aᵀ and Bᵀ D.
abbrev Pair (m n p : Type) := State m n × State n p

def change (s : Pair m n p) : Pair m n p := (frame 1 V s.1, frame V 1 s.2)

def output (s : Pair m n p) := s.1.1 * s.2.1

lemma output_same (hv : Vᵀ * V = 1) (s : Pair m n p) :
    output (change V s) = output s := by
  change rot 1 V s.1.1 * rot V 1 s.2.1 = _
  rw [rot_mul 1 V 1 hv]
  simp only [rot, transpose_one, Matrix.one_mul, Matrix.mul_one, output]

abbrev Batch (m p : Type) := Config × Config × (Matrix m p ℝ → Matrix m p ℝ)

def both (s : Pair m n p) (z : Batch m p) : Pair m n p :=
  let D := z.2.2 (output s)
  (update z.1 s.1 (D * s.2.1ᵀ),update z.2.1 s.2 (s.1.1ᵀ * D))

theorem both_rot (hv : Vᵀ * V = 1) (s : Pair m n p) (z : Batch m p) :
    both (change V s) z = change V (both s z) := by
  have h (q : Type) [Fintype q] [DecidableEq q] :
      (1 : Matrix q q ℝ)ᵀ * 1 = 1 := by simp
  have hh (D : Matrix m p ℝ) : rot 1 1 D = D := by simp [rot]
  have left (D : Matrix m p ℝ) :
      D * (rot V 1 s.2.1)ᵀ = rot 1 V (D * s.2.1ᵀ) := by
    rw [rot_trans, ← rot_mul 1 1 V (h p), hh]
  have right (D : Matrix m p ℝ) :
      (rot 1 V s.1.1)ᵀ * D = rot V 1 (s.1.1ᵀ * D) := by
    rw [rot_trans, ← rot_mul V 1 1 (h m), hh]
  unfold both
  rw [output_same V hv]
  change (update _ (frame 1 V s.1) (_ * (rot V 1 s.2.1)ᵀ),
    update _ (frame V 1 s.2) ((rot 1 V s.1.1)ᵀ * _)) = _
  rw [left, right, update_rot 1 V (h m) hv, update_rot V 1 hv (h p)]
  rfl

theorem same_product (hv : Vᵀ * V = 1) (s : Pair m n p) (zs : List (Batch m p)) :
    output (zs.foldl both (change V s)) = output (zs.foldl both s) := by
  induction zs generalizing s with
  | nil => exact output_same V hv s
  | cons z zs ih =>
    rw [List.foldl_cons, both_rot V hv, List.foldl_cons, ih]

#print axioms ns_rot
#print axioms dir_rot
#print axioms update_rot
#print axioms history_rot
#print axioms identical_back
#print axioms both_rot
#print axioms same_product
end MuonCheck
