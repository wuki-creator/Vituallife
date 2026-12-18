import Init

/- Four-sample integer signals. A finite encoding of histories, not a physical
   quantum state. The examples specify a toy cell, not a biological axiom. -/
namespace Wave

structure Trace where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

-- Real DFT coordinates: DC, Re(X1), Im(X1), Nyquist. X3 = conjugate X1.
def spectrum (s : Trace) : Trace :=
  ⟨s.a+s.b+s.c+s.d, s.a-s.c, s.d-s.b, s.a-s.b+s.c-s.d⟩
def synth4 (z : Trace) : Trace :=
  ⟨z.a + z.d + 2*z.b, z.a - z.d - 2*z.c,
   z.a + z.d - 2*z.b, z.a - z.d + 2*z.c⟩
def decode (z : Trace) : Trace :=
  let t := synth4 z
  ⟨t.a/4,t.b/4,t.c/4,t.d/4⟩
theorem inverse (s : Trace) : decode (spectrum s) = s := by
  cases s
  simp only [decode,synth4,spectrum,Trace.mk.injEq]
  exact ⟨by omega,by omega,by omega,by omega⟩
theorem unique (x y : Trace) (h : spectrum x = spectrum y) : x = y := by
  rw [← inverse x, ← inverse y, h]

-- Fixed context: any deterministic readout of these four samples factors
-- through the full spectrum. Extra context is carried unchanged.
theorem representation {C A : Type} (readout : C → Trace → A) :
    ∃ g : C → Trace → A, ∀ c s, g c (spectrum s) = readout c s := by
  exact ⟨fun c z => readout c (decode z), fun c s => by simp only [inverse]⟩

inductive Endpoint where
  | sustained | isolated | load | memory
  deriving DecidableEq

-- Non-circular temporal order. At threshold 1, a neighboring on pair counts
-- as one sustained event. An on sample with both neighbors off is isolated.
def on (v : Int) : Int := if 0 < v then 1 else 0
def pair (x y : Int) : Int := on x * on y
def solo (x y z : Int) : Int := (1 - on x)*on y*(1 - on z)
def fate (s : Trace) : Endpoint → Int
  | .sustained => pair s.a s.b + pair s.b s.c + pair s.c s.d
  | .isolated => solo 0 s.a s.b + solo s.a s.b s.c + solo s.b s.c s.d + solo s.c s.d 0
  | .load => s.a + s.b + s.c + s.d
  | .memory => s.a + 2*s.b + 4*s.c + 8*s.d

def adjacent : Trace := ⟨1,1,0,0⟩
def split : Trace := ⟨1,0,1,0⟩
theorem equal_load_distinct_readouts :
    fate adjacent .load = fate split .load ∧
    fate adjacent .sustained > fate split .sustained ∧
    fate adjacent .isolated < fate split .isolated := by decide

-- A one-site change detects a tensor difference, even for arbitrary
-- index types such as experimental condition x cell x time window.
def tensor {I : Type} (x : I → Trace) (i : I) (k : Endpoint) := fate (x i) k
theorem intervention {I : Type} (x : I → Trace) (drug : I → Trace → Trace)
    (i : I) (k : Endpoint) (h : fate (drug i (x i)) k ≠ fate (x i) k) :
    tensor (fun j => drug j (x j)) ≠ tensor x := by
  intro e
  exact h (congrFun (congrFun e i) k)

-- A concrete sufficient condition with no assumption on readout values.
theorem threshold_cross {I : Type} (x : I → Trace) (drug : I → Trace → Trace)
    (i : I) (pre : x i = split) (post : drug i split = adjacent) :
    tensor (fun j => drug j (x j)) ≠ tensor x := by
  apply intervention x drug i .sustained
  rw [pre, post]
  decide

-- A family of interventions moves the third activation to the second slot.
-- Its amplitude may vary. An adjacent pair replaces two isolated samples.
theorem change_spacing (a b : Int) (ha : 0 < a) (hb : 0 < b) :
    fate ⟨a,b,0,0⟩ .load = fate ⟨a,0,b,0⟩ .load ∧
    fate ⟨a,b,0,0⟩ .sustained = 1 ∧ fate ⟨a,0,b,0⟩ .sustained = 0 ∧
    fate ⟨a,b,0,0⟩ .isolated = 0 ∧ fate ⟨a,0,b,0⟩ .isolated = 2 := by
  simp [fate, pair, solo, on, ha, hb]

-- Without a known decoder, observed endpoints do not identify the stimulus.
theorem amplitude_blind (a b : Int) (ha : 0 < a) (hb : 0 < b) :
    fate ⟨a,b,0,0⟩ .sustained = fate adjacent .sustained ∧
    fate ⟨a,b,0,0⟩ .isolated = fate adjacent .isolated := by
  simp [adjacent, fate, pair, solo, on, ha, hb]

-- Same spectral power for a reversed trace but different temporal readout.
def power (s : Trace) : Int × Int × Int :=
  let z := spectrum s
  (z.a*z.a, z.b*z.b + z.c*z.c, z.d*z.d)
theorem lost_order :
    power adjacent = power ⟨0,0,1,1⟩ ∧
    fate adjacent .memory ≠ fate ⟨0,0,1,1⟩ .memory := by decide
theorem invisible_change :
    spectrum adjacent ≠ spectrum ⟨0,0,1,1⟩ ∧
    fate adjacent .sustained = fate ⟨0,0,1,1⟩ .sustained ∧
    fate adjacent .isolated = fate ⟨0,0,1,1⟩ .isolated := by decide

-- Toy absorbing transition. Weights are integers out of 20. One precursor
-- either commits irreversibly, divides into two precursors, or stays.
def cw (s : Trace) : Int := min 3 (max 0 (fate s .sustained))
def bw (s : Trace) : Int := min 2 (max 0 (fate s .isolated))
def sw (s : Trace) : Int := 20 - cw s - bw s
theorem stochastic (s : Trace) :
    0 ≤ cw s ∧ 0 ≤ bw s ∧ 0 ≤ sw s ∧ cw s + bw s + sw s = 20 := by
  unfold sw cw bw
  omega
-- Expected committed and precursor counts multiplied by 20.
def next20 (s : Trace) (committed precursor : Int) : Int × Int :=
  (20*committed + cw s*precursor, (sw s + 2*bw s)*precursor)
theorem terminal_is_absorbing (s : Trace) (n : Int) :
    next20 s n 0 = (20*n,0) := by simp [next20]
theorem distinct_fates (n : Int) (hn : 0 < n) :
    (next20 adjacent 0 n).1 > (next20 split 0 n).1 ∧
    (next20 adjacent 0 n).2 < (next20 split 0 n).2 := by
  have a : cw adjacent = 1 := by decide
  have b : bw adjacent = 0 := by decide
  have c : cw split = 0 := by decide
  have d : bw split = 2 := by decide
  simp only [next20, sw, a, b, c, d]
  omega

-- Signed fixed-point spatial phase coordinates, with the same scale
-- absorbed into both readouts. w includes spatial and type coupling.
structure Source where
  w : Int
  re : Int
  im : Int
def scalar : List Source → Int
  | [] => 0
  | j::js => j.w*j.im + scalar js
def complexField : List Source → Int × Int
  | [] => (0,0)
  | j::js => (j.w*j.re + (complexField js).1, j.w*j.im + (complexField js).2)
theorem projection (js : List Source) : (complexField js).2 = scalar js := by
  induction js with
  | nil => rfl
  | cons j js ih => simp only [complexField,scalar,ih]
-- rx represents the receiver cosine. tx and ty absorb the normalization.
def drift (rx tx ty f : Int) := (rx*tx*f, rx*ty*f)
theorem field_equivalence (js : List Source) (rx tx ty : Int) :
    drift rx tx ty (complexField js).2 = drift rx tx ty (scalar js) := by
  rw [projection]
end Wave

#print axioms Wave.inverse
#print axioms Wave.representation
#print axioms Wave.threshold_cross
#print axioms Wave.change_spacing
#print axioms Wave.stochastic
#print axioms Wave.distinct_fates
#print axioms Wave.field_equivalence
