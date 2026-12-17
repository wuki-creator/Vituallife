import Init

/- Integer specification of the two-timescale filter in web/operator.js.
Units are thousandths. u is the quantized current input, f and s are the
two causal averages, w is a cell-specific mixing weight and e an energy.
No statistical or physiological claim is an axiom of this development. -/
namespace Pulse
def mix (w f s : Nat) : Nat := (w * f + (1000 - w) * s) / 1000
def response (u e w f s : Nat) : Nat :=
  min 1000 (u * (700 + 450 * e / 1000) * (500 + mix w f s) / 1000000)
def deform (u old a : Nat) : Nat :=
  if u = 0 then old else ((4000 - u) * old + u * a) / 4000

theorem silent (e w f s : Nat) : response 0 e w f s = 0 := by
  simp [response]
theorem bounded (u e w f s : Nat) : response u e w f s ≤ 1000 :=
  Nat.min_le_left _ _
theorem hold (d a : Nat) : deform 0 d a = d := by simp [deform]

theorem mix_bound (w f s : Nat) (hw : w ≤ 1000) (hf : f ≤ 1000)
    (hs : s ≤ 1000) : mix w f s ≤ 1000 := by
  have h := Nat.mul_le_mul_left w hf
  have h' := Nat.mul_le_mul_left (1000 - w) hs
  unfold mix
  omega

theorem invariant (u d a : Nat) (hu : u ≤ 1000) (hd : d ≤ 1000)
    (ha : a ≤ 1000) : deform u d a ≤ 1000 := by
  have h := Nat.mul_le_mul_left (4000 - u) hd
  have h' := Nat.mul_le_mul_left u ha
  unfold deform
  split <;> omega

theorem mix_equal (w x : Nat) (hw : w ≤ 1000) : mix w x x = x := by
  have hh : w + (1000 - w) = 1000 := by omega
  unfold mix
  rw [← Nat.add_mul, hh, Nat.mul_div_cancel_left _ (by decide : 0 < 1000)]

structure Input where
  u : Nat
  e : Nat
  w : Nat
  fast : Nat
  slow : Nat

def step (d : Nat) (p : Input) :=
  deform p.u d (response p.u p.e p.w p.fast p.slow)

theorem silent_interval (xs : List Input) (d : Nat)
    (hz : ∀ p ∈ xs, p.u = 0) : xs.foldl step d = d := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    have z := hz p (by simp)
    have he : step d p = d := by simp [step, z, hold]
    rw [List.foldl_cons, he]
    exact ih (fun q hq => hz q (by simp [hq]))

theorem stable (xs : List Input) (d : Nat) (hd : d ≤ 1000)
    (hu : ∀ p ∈ xs, p.u ≤ 1000) : xs.foldl step d ≤ 1000 := by
  induction xs generalizing d with
  | nil => exact hd
  | cons p ps ih =>
    rw [List.foldl_cons]
    exact ih _ (invariant _ _ _ (hu p (by simp)) hd (bounded ..))
      (fun q hq => hu q (by simp [hq]))

/- Two-tap power, scaled by m with c representing m cos(omega).
The result actually holds for arbitrary integer c and m. -/
def power (a b c m : Int) : Int :=
  (a*a + b*b)*m + 2*(a*b)*c
theorem reversal (a b c m : Int) : power a b c m = power b a c m := by
  unfold power
  rw [Int.add_comm (a*a), Int.mul_comm a b]
theorem power_is_not_injective :
    ∃ a b : Int, a ≠ b ∧ ∀ c m, power a b c m = power b a c m :=
  ⟨1, 2, by decide, reversal 1 2⟩
end Pulse

#print axioms Pulse.stable
#print axioms Pulse.silent_interval
#print axioms Pulse.power_is_not_injective
