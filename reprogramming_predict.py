"""
reprogramming_predict.py
========================
Prediction toolkit for Yamanaka-factor partial reprogramming as an
exposure-control problem, implementing the framework in:

    Odibo, A. "Why Yamanaka-Factor Rejuvenation Is A Biomaterials
    Problem." (Review)

Modules
-------
1. ExposureModel   : depot release -> free factor -> accumulated exposure phi,
                     for bolus and cyclic schedules
2. WindowModel     : the Olova two-speed window. Rejuvenation R(phi) and
                     retained identity I(phi); benefit = R*I; hazard of
                     identity loss / tumour; therapeutic index
3. MechanicsModel  : the carrier is not inert. Biphasic stiffness response
                     (Song 2024) derived from its stated mechanism, plus
                     viscoelastic and topographic modifiers
4. carrier_confound: Gate 3. Corrects an exposure-response curve measured
                     on a mechanically active scaffold
5. host_modifier   : effective vs delivered exposure in injured, aged and
                     NK-competent tissue
6. optimise_schedule: best cycle number / dose under a hazard constraint

=====================================================================
A STRUCTURAL ERROR THAT FUTURE PREDICTIVE MODELS MUST CORRECT
=====================================================================
The companion Pitt-Hopkins review scores scheduling with a benefit
functional (its Eq. 8)

    B(Delta) = INT_0^T P(t) * C(t) dt
    P(t) = exp(-t/tau_P)                      plastic capacity
    C(t) = 1 - exp(-(t-Delta)/tau_C)          correction delivered

and reports that restoring the factor 14 d before the enzyme "gives the
maximum", with later offsets retaining 92, 69, 42 and 25 per cent of it.

B HAS NO INTERIOR MAXIMUM. It is strictly decreasing in Delta, and

    sup B = tau_P * (1 - exp(-T/tau_P))

is approached only as Delta -> -infinity (13.8073 for tau_P=14, T=60;
B(-240) reaches 1.000000 of it). The "optimum at -14 d" is therefore an
artefact of the scan range: whatever earliest offset a modeller happens
to try is returned as the optimum, and the quoted percentages are
normalised to that arbitrary point.

The cause is structural, not numerical. B is monotone increasing in both
P and C, so it encodes "more plasticity is always better". It therefore
cannot express a therapeutic window at all, only a race to maximal
exposure. Both reviews state in prose that this is false -- a cortex
left permanently plastic cannot consolidate, and continuous OSKM kills
animals within a week -- but neither penalty appears in the equation.

THE CORRECTION. A benefit functional for any reprogramming-like
intervention needs a third, decreasing factor: a retained-identity or
safety term. Here

    benefit(phi) = R(phi) * I(phi)

with R increasing and I decreasing gives an interior optimum
(phi* = 0.575 at the default parameters), and removing I returns the
monotone, optimum-free behaviour of Eq. 8. Verify both with
`demonstrate_monotonicity_error()`.

Three consequences for anyone building such a model:
  (a) report whether an optimum is interior or on the boundary of the
      search, and widen the search until that is settled;
  (b) never calibrate against a single surrogate that moves monotonically
      with exposure (epigenetic age is one) -- doing so optimises toward
      the edge of the window, which the review itself warns about;
  (c) make the harm term explicit, not implicit in a scan bound.

Parameters below are ILLUSTRATIVE order-of-magnitude values chosen to
show the structure of each result. Every one is a keyword argument.

Usage:   python reprogramming_predict.py
Requires: numpy, scipy, matplotlib
License:  MIT
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, asdict
from scipy.integrate import solve_ivp, quad
from scipy.optimize import least_squares, brentq

__all__ = ["ExposureModel", "WindowModel", "MechanicsModel",
           "carrier_confound_correction", "host_modifier",
           "optimise_schedule", "demonstrate_monotonicity_error"]


# =====================================================================
# 1. EXPOSURE
# =====================================================================
@dataclass
class ExposureModel:
    """Depot release -> free factor concentration -> accumulated exposure.

        dM/dt   = -k_rel * M                      depot
        dE/dt   =  k_rel * M - k_e * E            free factor
        dphi/dt =  k_on * E/(K_E + E) - k_off*phi accumulated progress

    phi is the reprogramming progress variable: rejuvenation and identity
    loss are both read off it, on different schedules (Olova 2018).
    k_off represents reversion once factors are withdrawn.
    """
    k_rel: float = 0.5      # depot release rate, 1/day
    k_e: float = 1.0        # factor clearance rate, 1/day
    k_on: float = 1.2       # max progress rate, 1/day
    K_E: float = 0.5        # half-saturating factor concentration
    k_off: float = 0.25     # reversion rate of phi, 1/day

    def simulate(self, dose: float, cycles: int = 1, period: float = 10.0,
                 T: float = 40.0, n_out: int = 400):
        """Return (t, E, phi) for `cycles` depots of `dose`, `period` apart."""
        def rhs(t, s):
            M, E, p = s
            return [-self.k_rel*M,
                    self.k_rel*M - self.k_e*E,
                    self.k_on*E/(self.K_E + E) - self.k_off*p]
        ts, Es, ps = [], [], []
        s0 = [0.0, 0.0, 0.0]
        for c in range(cycles):
            s0 = [s0[0] + dose, s0[1], s0[2]]
            span = (0.0, period if c < cycles - 1 else T - c*period)
            if span[1] <= 0:
                break
            sol = solve_ivp(rhs, span, s0, dense_output=True, max_step=0.2,
                            rtol=1e-8, atol=1e-10)
            tt = np.linspace(*span, n_out)
            y = sol.sol(tt)
            ts.append(tt + c*period); Es.append(y[1]); ps.append(y[2])
            s0 = list(sol.y[:, -1])
        return (np.concatenate(ts), np.concatenate(Es), np.concatenate(ps))

    def peak_phi(self, dose: float, **kw) -> float:
        return float(self.simulate(dose, **kw)[2].max())


# =====================================================================
# 2. THE WINDOW
# =====================================================================
@dataclass
class WindowModel:
    """The Olova two-speed window.

        R(phi) = 1 - exp(-phi/phi_R)              rejuvenation, fast
        I(phi) = 1/(1 + (phi/phi_50)^h)           identity retained, later
        benefit(phi) = R(phi) * I(phi)            interior optimum
        hazard(phi)  = lam0 * (phi/phi_tox)^m     identity loss / tumour

    The product form is the correction described in this module's header:
    a model without I has no interior optimum and cannot express a window.
    """
    phi_R: float = 0.35      # exposure scale of rejuvenation
    phi_50: float = 1.00     # exposure at which half of identity is lost
    h: float = 4.0           # steepness of identity loss
    lam0: float = 0.02       # hazard scale per cycle
    phi_tox: float = 1.0     # reference exposure for hazard
    m_tox: float = 3.0       # hazard exponent (superlinear in exposure)

    def rejuvenation(self, phi): return 1.0 - np.exp(-np.asarray(phi, float)/self.phi_R)
    def identity(self, phi):     return 1.0/(1.0 + (np.asarray(phi, float)/self.phi_50)**self.h)
    def benefit(self, phi):      return self.rejuvenation(phi)*self.identity(phi)
    def hazard(self, phi):       return self.lam0*(np.asarray(phi, float)/self.phi_tox)**self.m_tox

    def benefit_monotone(self, phi):
        """The DEFECTIVE form: rejuvenation only, no identity term.
        Retained so the error can be demonstrated, not for use."""
        return self.rejuvenation(phi)

    def optimum(self, phi_max: float = 6.0, n: int = 60001):
        """(phi*, benefit*) and whether the optimum is interior."""
        g = np.linspace(1e-6, phi_max, n)
        b = self.benefit(g)
        i = int(np.argmax(b))
        return float(g[i]), float(b[i]), bool(0 < i < n - 1)

    def window(self, frac: float = 0.5, phi_max: float = 6.0, n: int = 60001):
        """Exposure interval retaining `frac` of peak benefit."""
        g = np.linspace(1e-6, phi_max, n)
        b = self.benefit(g)
        ok = g[b >= frac*b.max()]
        return (float(ok[0]), float(ok[-1])) if ok.size else (np.nan, np.nan)

    def therapeutic_index(self, phi):
        """benefit per unit hazard."""
        phi = np.asarray(phi, float)
        return self.benefit(phi)/np.maximum(self.hazard(phi), 1e-12)

    def as_dict(self): return asdict(self)


# =====================================================================
# 3. THE CARRIER IS NOT INERT
# =====================================================================
@dataclass
class MechanicsModel:
    """Biphasic stiffness response, from the mechanism Song (2024) reports.

    G-actin available for nuclear co-transport rises as the matrix softens;
    importin-9, the carrier that transport needs, is depleted on the
    softest gels. HAT1 nuclear delivery follows the product, so the
    response has an INTERIOR maximum:

        g(E)   = 1/(1 + (E/E_g)^n_g)              rises as E falls
        i9(E)  = (E/E_i)^n_i/(1 + (E/E_i)^n_i)    falls as E falls
        m(E)  ~= g(E) * i9(E)

    IMPORTANT (the review's own caveat): the 20 kPa optimum is for
    BAM-driven fibroblast-to-neuron conversion, not OSKM reprogramming,
    and comes from one research programme. Treat `E_peak` as a hypothesis
    to be re-measured in the intended cell type, not a design constant.
    """
    E_g: float = 39.34       # kPa, G-actin gradient midpoint
    n_g: float = 4.933
    E_i: float = 4.55        # kPa, importin-9 depletion midpoint
    n_i: float = 0.554
    tau_relax_s: float = 100.0   # stress-relaxation time, s
    visco_gain: float = 0.35     # max fractional gain from fast relaxation
    topo_gain: float = 3.2       # early-phase multiplier from microgrooves

    def stiffness_response(self, E_kPa):
        E = np.asarray(E_kPa, float)
        g = 1.0/(1.0 + (E/self.E_g)**self.n_g)
        i9 = (E/self.E_i)**self.n_i/(1.0 + (E/self.E_i)**self.n_i)
        return g*i9

    def relative_response(self, E_kPa, n=20001):
        grid = np.logspace(-1, 3, n)
        return self.stiffness_response(E_kPa)/self.stiffness_response(grid).max()

    def optimum_stiffness(self, n=20001):
        grid = np.logspace(-1, 3, n)
        return float(grid[int(np.argmax(self.stiffness_response(grid)))])

    def viscoelastic_gain(self, tau_relax_s: float | None = None):
        """Stress relaxation acts beyond elastic modulus (Wu 2025).
        Fast-relaxing matrices gain; a purely elastic one gains nothing."""
        t = self.tau_relax_s if tau_relax_s is None else tau_relax_s
        return 1.0 + self.visco_gain/(1.0 + (t/100.0))

    def topography_gain(self, phase: str = "early"):
        """Microgrooves lower an EARLY epigenetic barrier and do not carry
        cells through the process (Downing 2013): colonies formed on
        grooves with miR302/367 could not be expanded. A scaffold model
        that applies this gain to the whole trajectory will over-predict."""
        return self.topo_gain if phase == "early" else 1.0

    def total_gain(self, E_kPa, tau_relax_s=None, phase="early"):
        return (self.relative_response(E_kPa)
                * self.viscoelastic_gain(tau_relax_s)
                * self.topography_gain(phase))

    def calibrate(self, E_obs, rel_obs, E_peak, verbose=True):
        """Fit the two gradients to relative response data, with
        stationarity imposed at `E_peak`. Three stiffness levels do not
        by themselves locate an interior optimum, so the constraint is
        what pins it."""
        E_obs = np.asarray(E_obs, float); rel_obs = np.asarray(rel_obs, float)

        def dlog(E, E_g, n_g, E_i, n_i):
            return (n_i/(1.0 + (E/E_i)**n_i)
                    - n_g*(E/E_g)**n_g/(1.0 + (E/E_g)**n_g))

        def resid(x):
            E_g, n_g, E_i, n_i = np.exp(x)
            y = self.__class__(E_g=E_g, n_g=n_g, E_i=E_i, n_i=n_i).stiffness_response(E_obs)
            y = y/y.max()
            return np.concatenate([y - rel_obs, [5.0*dlog(E_peak, E_g, n_g, E_i, n_i)]])

        best, cost = None, np.inf
        for s in ([30, 2, 6, 2], [40, 3, 8, 1.5], [25, 1.5, 10, 3], [60, 2.5, 5, 1.2]):
            try:
                sol = least_squares(resid, np.log(s))
                if sol.cost < cost: cost, best = sol.cost, sol
            except Exception:
                pass
        self.E_g, self.n_g, self.E_i, self.n_i = np.exp(best.x)
        if verbose:
            print(f"  calibrated: E_g={self.E_g:.2f} kPa n_g={self.n_g:.3f} "
                  f"E_i={self.E_i:.2f} kPa n_i={self.n_i:.3f}")
            print(f"    optimum at {self.optimum_stiffness():.2f} kPa "
                  f"(target {E_peak:g})")
        return self


# =====================================================================
# 4. GATE 3: THE CARRIER CONFOUND
# =====================================================================
def carrier_confound_correction(phi_measured, mech: MechanicsModel,
                                E_kPa: float, tau_relax_s: float | None = None,
                                phase: str = "early"):
    """Gate 3. An exposure-response curve measured on a mechanically
    active scaffold is a property of the CONSTRUCT, not of the factors.

    Returns the factor-attributable exposure. Without the correction, a
    scaffold that raises reprogramming severalfold through mechanics
    alone is credited to dose, and the calibration transfers to no other
    carrier. The control is a factor-free, mechanically matched arm run
    once at the start.
    """
    return np.asarray(phi_measured, float)/mech.total_gain(E_kPa, tau_relax_s, phase)


# =====================================================================
# 5. HOST CONTEXT
# =====================================================================
def host_modifier(injured: bool = False, aged: bool = False,
                  nk_competent: bool = True,
                  il6_gain: float = 1.8, age_gain: float = 1.3,
                  nk_clearance: float = 0.45):
    """Effective exposure multiplier. Injury and senescence are permissive
    through IL-6 (Mosteiro 2016); NK cells remove partially reprogrammed
    cells (Melendez 2022). A release profile calibrated in young, healthy,
    immunocompetent animals does not produce the same exposure in the aged
    comorbid tissue the therapy is for.
    """
    g = 1.0
    if injured: g *= il6_gain
    if aged:    g *= age_gain
    if nk_competent: g *= (1.0 - nk_clearance)
    return g


# =====================================================================
# 6. SCHEDULE OPTIMISATION
# =====================================================================
def optimise_schedule(expo: ExposureModel, win: WindowModel,
                      total_dose: float = 1.2, max_cycles: int = 8,
                      period: float = 10.0, T: float = 60.0,
                      hazard_cap: float = 0.01):
    """Choose the cycle count that maximises benefit at matched total dose
    subject to a per-cycle hazard cap. Returns a list of dicts."""
    out = []
    for c in range(1, max_cycles + 1):
        dose = total_dose/c
        t, E, phi = expo.simulate(dose, cycles=c, period=period, T=T)
        pk = float(phi.max())
        rec = dict(cycles=c, dose=dose, peak_phi=pk,
                   benefit=float(win.benefit(pk)),
                   hazard=float(win.hazard(pk)),
                   feasible=bool(win.hazard(pk) <= hazard_cap))
        out.append(rec)
    return out


# =====================================================================
# 7. THE ERROR, DEMONSTRATED
# =====================================================================
def demonstrate_monotonicity_error(tau_P=14.0, tau_C=7.0, T=60.0,
                                   offsets=(-240, -120, -60, -28, -14, -7, 0, 7, 14)):
    """Show that the Pitt-Hopkins Eq. 8 functional has no interior optimum,
    and that adding an identity term restores one. See the module header."""
    def B(D):
        lo = max(0.0, D)
        if lo >= T: return 0.0
        return quad(lambda t: np.exp(-t/tau_P)*(1.0 - np.exp(-(t - D)/tau_C)),
                    lo, T, limit=200)[0]
    vals = np.array([B(d) for d in offsets])
    ceiling = tau_P*(1.0 - np.exp(-T/tau_P))
    print("  offset (d)      B        fraction of supremum")
    for d, v in zip(offsets, vals):
        print(f"  {d:+8.0f}   {v:8.4f}        {v/ceiling:.6f}")
    print(f"  analytic supremum tau_P*(1-exp(-T/tau_P)) = {ceiling:.4f}")
    print(f"  strictly decreasing in offset: {bool(np.all(np.diff(vals) < 0))}")
    print(f"  interior stationary point    : "
          f"{bool(np.any((np.diff(vals)[:-1] > 0) & (np.diff(vals)[1:] < 0)))}")
    win = WindowModel()
    phi_star, b_star, interior = win.optimum()
    g = np.linspace(1e-6, 6.0, 60001)
    j = int(np.argmax(win.benefit_monotone(g)))
    print(f"  corrected benefit R*I: optimum phi = {phi_star:.3f} "
          f"(benefit {b_star:.3f}), interior = {interior}")
    print(f"  without the identity term: optimum at phi = {g[j]:.3f} "
          f"(grid edge), interior = {bool(0 < j < len(g)-1)}")
    return dict(ceiling=ceiling, B=vals, phi_star=phi_star, interior=interior)


# =====================================================================
# DEMONSTRATION
# =====================================================================
def _demo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bar = "=" * 70
    print(bar); print("YAMANAKA PARTIAL REPROGRAMMING - EXPOSURE PREDICTION"); print(bar)

    print("\n[0] THE ERROR: is the published benefit functional optimisable?")
    demonstrate_monotonicity_error()

    win = WindowModel()
    phi_star, b_star, interior = win.optimum()
    lo, hi = win.window(0.5)
    print(f"\n[1] Therapeutic window")
    print(f"    optimum exposure phi*       = {phi_star:.3f} (benefit {b_star:.3f})")
    print(f"    50%-of-peak band            = [{lo:.3f}, {hi:.3f}]  ({hi/lo:.1f}x wide)")
    print(f"    hazard at phi*              = {float(win.hazard(phi_star)):.4f} /cycle")
    print(f"    hazard at 2x phi*           = {float(win.hazard(2*phi_star)):.4f} /cycle "
          f"({float(win.hazard(2*phi_star)/win.hazard(phi_star)):.0f}x)")

    mech = MechanicsModel().calibrate([1.0, 20.0, 40.0], [0.45, 1.0, 0.55], 20.0)
    print(f"\n[2] Carrier mechanics (NOT inert)")
    print(f"    relative response at  1 kPa = {float(mech.relative_response(1.0)):.3f}")
    print(f"    relative response at 20 kPa = {float(mech.relative_response(20.0)):.3f}")
    print(f"    relative response at 40 kPa = {float(mech.relative_response(40.0)):.3f}")
    print("    a 1-vs-40 kPa two-point test would report 'stiffer is better'")
    print("    and miss the interior optimum entirely (Song 2024).")
    print(f"    viscoelastic gain, tau=10 s = {mech.viscoelastic_gain(10.0):.3f}")
    print(f"    topography gain, early/late = {mech.topography_gain('early'):.2f} / "
          f"{mech.topography_gain('late'):.2f}")

    print(f"\n[3] Gate 3: correcting a curve measured on that scaffold")
    phi_meas = 1.0
    phi_true = float(carrier_confound_correction(phi_meas, mech, 20.0, 10.0, "early"))
    print(f"    measured phi {phi_meas:.2f} on a 20 kPa fast-relaxing grooved")
    print(f"    scaffold corresponds to factor-attributable phi {phi_true:.3f}")
    print(f"    -> attributing all of it to dose overstates potency "
          f"{phi_meas/phi_true:.1f}-fold")

    print(f"\n[4] Host context (effective / delivered exposure)")
    for lab, kw in (("young, healthy, NK-intact", dict()),
                    ("injured, NK-intact", dict(injured=True)),
                    ("aged + injured, NK-intact", dict(aged=True, injured=True)),
                    ("aged + injured, NK-depleted", dict(aged=True, injured=True,
                                                         nk_competent=False))):
        print(f"    {lab:30s} x{host_modifier(**kw):.2f}")

    expo = ExposureModel()
    print(f"\n[5] Schedule at matched total dose 1.2 (hazard cap 0.01/cycle)")
    print("    cycles  dose   peak phi   benefit   hazard   feasible")
    for r in optimise_schedule(expo, win):
        print(f"    {r['cycles']:^6d}  {r['dose']:.3f}    {r['peak_phi']:.3f}"
              f"     {r['benefit']:.3f}    {r['hazard']:.4f}    {r['feasible']}")

    # ---- figure ----
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    g = np.linspace(1e-4, 3.0, 2000)

    a = ax[0, 0]
    Ds = np.linspace(-120, 28, 400)
    Bv = np.array([quad(lambda t, D=D: np.exp(-t/14.0)*(1-np.exp(-(t-D)/7.0)),
                        max(0.0, D), 60.0, limit=200)[0] for D in Ds])
    a.plot(Ds, Bv, lw=2, color="#B07C4F")
    a.axhline(14.0*(1-np.exp(-60/14.0)), ls=":", color="grey")
    a.plot([-14], [Bv[np.argmin(abs(Ds+14))]], "o", color="#B2182B")
    a.set_xlabel("factor restoration offset (d)"); a.set_ylabel("benefit B")
    a.set_title("Defective: monotone, no optimum")

    b = ax[0, 1]
    b.plot(g, win.rejuvenation(g), "--", label="rejuvenation R")
    b.plot(g, win.identity(g), ":", label="identity I")
    b.plot(g, win.benefit(g), lw=2, color="#B2182B", label="benefit R x I")
    b.plot([phi_star], [b_star], "o", color="#B2182B")
    b.legend(frameon=False, fontsize=8)
    b.set_xlabel("accumulated exposure phi"); b.set_ylabel("fraction")
    b.set_title("Corrected: interior optimum")

    c = ax[1, 0]
    Es = np.logspace(np.log10(0.3), np.log10(60), 400)
    c.semilogx(Es, mech.relative_response(Es), lw=2, color="#B2182B")
    c.plot([1, 20, 40], [0.45, 1.0, 0.55], "o", mfc="white", color="#B2182B")
    c.plot([1, 40], [0.45, 0.55], color="#B07C4F")
    c.set_xlabel("substrate stiffness (kPa)"); c.set_ylabel("relative conversion")
    c.set_title("Carrier mechanics are biphasic")

    d = ax[1, 1]
    d.axhspan(lo, hi, color="#B2182B", alpha=0.10, lw=0)
    for cyc, dose in ((1, 1.2), (2, 0.6), (4, 0.3)):
        t, E, phi = expo.simulate(dose, cycles=cyc, period=10.0, T=40.0)
        d.plot(t, phi, label=f"{cyc} x {dose:.1f}")
    d.legend(frameon=False, fontsize=8, title="cycles x dose")
    d.set_xlabel("time (d)"); d.set_ylabel("exposure phi")
    d.set_title("Equal total dose, different peak")

    for row in ax:
        for a_ in row:
            a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("reprogramming_prediction.png", dpi=200)
    print("\nFigure written: reprogramming_prediction.png")
    print(bar)


if __name__ == "__main__":
    _demo()
