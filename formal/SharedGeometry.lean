import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Two full spectral coordinate systems on the same response panel.
All statements concern exact real arithmetic. The bases are assumptions
on the decompositions, not hypotheses equating the learned predictors. -/

noncomputable section
open scoped RealInnerProductSpace

namespace SharedGeometry

variable {ι : Type} [Fintype ι]
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

abbrev Coords (ι : Type) [Fintype ι] := EuclideanSpace ℝ ι
abbrev Panel := Coords (Fin 512)

section Coordinates
variable (W M : OrthonormalBasis ι ℝ E)

/-- Synthesize graph coefficients, then analyse the same vector in the SVD basis. -/
def bridge : Coords ι ≃ₗᵢ[ℝ] Coords ι :=
  W.repr.symm.trans M.repr

theorem same_response (x : E) :
    bridge W M (W.repr x) = M.repr x := by
  change M.repr (W.repr.symm (W.repr x)) = M.repr x
  rw [W.repr.symm_apply_apply]

theorem round_trip (x : Coords ι) :
    bridge M W (bridge W M x) = x := by
  change W.repr (M.repr.symm (M.repr (W.repr.symm x))) = x
  rw [M.repr.symm_apply_apply, W.repr.apply_symm_apply]

theorem preserve_distance (u v : Coords ι) :
    dist (bridge W M u) (bridge W M v) = dist u v :=
  (bridge W M).isometry.dist_eq u v

theorem preserve_inner (u v : Coords ι) :
    ⟪bridge W M u, bridge W M v⟫_ℝ = ⟪u, v⟫_ℝ :=
  (bridge W M).inner_map_map u v

theorem same_topology (s : Set (Coords ι)) :
    IsOpen ((bridge W M) ⁻¹' s) ↔ IsOpen s :=
  (bridge W M).toHomeomorph.isOpen_preimage

/-- A coordinate change cannot eliminate a discrepancy between predictions. -/
theorem prediction_gap (x y : E) :
    dist (bridge W M (W.repr x)) (M.repr y) = dist x y := by
  rw [same_response]
  exact M.repr.isometry.dist_eq x y

/-- A change of basis commutes with a scalar affine blend. -/
theorem blend_coordinates (a : ℝ) (x y : E) :
    M.repr (x + a • (y - x)) =
      M.repr x + a • (bridge W M (W.repr y) - M.repr x) := by
  rw [same_response, map_add, map_smul, map_sub]

/-- Synthesis after a coefficient-domain operation. No linearity is assumed. -/
def decoded (F : Coords ι → Coords ι) (x : E) : E :=
  W.repr.symm (F (W.repr x))

/-- Necessary AND sufficient for two such operations to agree on every response. -/
theorem equal_iff_intertwine (F G : Coords ι → Coords ι) :
    decoded W F = decoded M G ↔
      ∀ z, bridge W M (F z) = G (bridge W M z) := by
  constructor
  · intro h z
    have he := congrArg (fun x => M.repr x) (congrFun h (W.repr.symm z))
    change M.repr (W.repr.symm (F (W.repr (W.repr.symm z)))) =
      M.repr (M.repr.symm (G (M.repr (W.repr.symm z)))) at he
    rw [W.repr.apply_symm_apply, M.repr.apply_symm_apply] at he
    exact he
  · intro h
    funext x
    apply M.repr.injective
    change M.repr (W.repr.symm (F (W.repr x))) =
      M.repr (M.repr.symm (G (M.repr x)))
    rw [M.repr.apply_symm_apply]
    have he := h (W.repr x)
    rw [same_response] at he
    exact he

end Coordinates

/-- Concrete dimension used by the paired screens. -/
theorem shared_512 (W M : OrthonormalBasis (Fin 512) ℝ Panel) (x y : Panel) :
    dist (W.repr x) (W.repr y) = dist (M.repr x) (M.repr y) :=
  (W.repr.isometry.dist_eq x y).trans (M.repr.isometry.dist_eq x y).symm

section GraphPenalty
variable (L : E →ₗ[ℝ] E)

/-- Squared distance, not itself a metric. The metric is its square root. -/
def energy (x y : E) : ℝ := dist x y ^ 2 + ‖L (x-y)‖ ^ 2

theorem graph_bounds (bound : ∀ v, ‖L v‖ ≤ 2 * ‖v‖) (x y : E) :
    dist x y ^ 2 ≤ energy L x y ∧ energy L x y ≤ 5 * dist x y ^ 2 := by
  unfold energy
  constructor
  · exact le_add_of_nonneg_right (sq_nonneg _)
  · rw [dist_eq_norm]
    have h := mul_self_le_mul_self (norm_nonneg _) (bound (x-y))
    nlinarith only [h]

/-- A ball of radius r is tested directly using squared energy < r². -/
def energyOpen (s : Set E) : Prop :=
  ∀ x ∈ s, ∃ r : ℝ, 0 < r ∧ ∀ y, energy L y x < r^2 → y ∈ s

theorem graph_topology (bound : ∀ v, ‖L v‖ ≤ 2 * ‖v‖) (s : Set E) :
    energyOpen L s ↔ IsOpen s := by
  rw [Metric.isOpen_iff]
  constructor
  · intro h x hx
    obtain ⟨r, hr, hs⟩ := h x hx
    refine ⟨r / 3, by linarith, ?_⟩
    intro y hy
    apply hs y
    have hdist : dist y x < r / 3 := hy
    have hsq : dist y x ^ 2 < (r / 3) ^ 2 := by
      nlinarith only [mul_pos (sub_pos.mpr hdist)
        (add_pos_of_pos_of_nonneg (show 0 < r / 3 by linarith) (show 0 ≤ dist y x from dist_nonneg))]
    nlinarith only [hsq, (graph_bounds L bound y x).2, sq_nonneg r]
  · intro h x hx
    obtain ⟨r, hr, hs⟩ := h x hx
    refine ⟨r, hr, ?_⟩
    intro y hy
    apply hs
    change dist y x < r
    apply lt_of_not_ge
    intro hge
    have hmul := mul_self_le_mul_self hr.le hge
    nlinarith only [hmul, (graph_bounds L bound y x).1, hy]

end GraphPenalty

/-- Pullback to any model's latent states separates points exactly for an
injective decoder. The other pseudometric laws come from the target metric. -/
theorem separates_iff {Z : Type} (f : Z → E) :
    (∀ x y, dist (f x) (f y) = 0 → x = y) ↔ Function.Injective f := by
  constructor
  · intro h x y he
    exact h x y (dist_eq_zero.mpr he)
  · intro h x y hd
    exact h (dist_eq_zero.mp hd)

/-- A fixed projection can destroy separation even in two dimensions. -/
theorem masked_collision :
    ∃ x y : ℝ × ℝ, x ≠ y ∧ dist x.1 y.1 = 0 := by
  exact ⟨(0,0), (0,1), by simp, dist_self _⟩

/-- Residual r = truth - MagAOP, direction d = Wave - MagAOP.
This is a squared-error identity, not a statement about Pearson correlation. -/
theorem loss_expansion (r d : E) (a : ℝ) :
    ‖r - a • d‖ ^ 2 = ‖r‖ ^ 2 - 2*a*⟪r,d⟫_ℝ + a^2 * ‖d‖^2 := by
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
    mul_pow, sq_abs]
  ring

theorem blend_improves_iff (r d : E) {a : ℝ} (ha : 0 < a) :
    ‖r - a • d‖ ^ 2 < ‖r‖ ^ 2 ↔ a * ‖d‖^2 < 2 * ⟪r,d⟫_ℝ := by
  rw [loss_expansion]
  constructor
  · intro h
    apply lt_of_mul_lt_mul_left _ ha.le
    linarith only [h]
  · intro h
    linarith only [mul_lt_mul_of_pos_left h ha]

end SharedGeometry

#print axioms SharedGeometry.same_response
#print axioms SharedGeometry.round_trip
#print axioms SharedGeometry.preserve_distance
#print axioms SharedGeometry.preserve_inner
#print axioms SharedGeometry.same_topology
#print axioms SharedGeometry.prediction_gap
#print axioms SharedGeometry.blend_coordinates
#print axioms SharedGeometry.equal_iff_intertwine
#print axioms SharedGeometry.shared_512
#print axioms SharedGeometry.graph_bounds
#print axioms SharedGeometry.graph_topology
#print axioms SharedGeometry.separates_iff
#print axioms SharedGeometry.masked_collision
#print axioms SharedGeometry.loss_expansion
#print axioms SharedGeometry.blend_improves_iff
