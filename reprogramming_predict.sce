// =====================================================================
// reprogramming_predict.sce
// Yamanaka-factor partial reprogramming as an exposure-control problem.
//                                                       SCILAB VERSION
// Implements the framework in:
//   Odibo, A. "Why Yamanaka-Factor Rejuvenation Is A Biomaterials
//   Problem." (Review)
//
// Sections
//   1 exposure   : depot release -> free factor -> accumulated exposure phi
//   2 window     : Olova two-speed window; benefit = R(phi)*I(phi); hazard
//   3 mechanics  : biphasic stiffness (Song 2024) from its stated mechanism
//   4 gate 3     : correcting a curve measured on an active scaffold
//   5 host       : effective vs delivered exposure
//   6 schedule   : cycles vs dose under a hazard cap
//   7 error      : the monotonicity defect, demonstrated
//
// =====================================================================
// A STRUCTURAL ERROR THAT FUTURE PREDICTIVE MODELS MUST CORRECT
// =====================================================================
// The companion Pitt-Hopkins review scores scheduling with
//     B(D) = INT_0^T exp(-t/tau_P) * (1 - exp(-(t-D)/tau_C)) dt
// and reports an optimum 14 d before the enzyme. B HAS NO INTERIOR
// MAXIMUM: it is strictly decreasing in D, with supremum
// tau_P*(1-exp(-T/tau_P)) approached only as D -> -infinity, so the
// "optimum" is an artefact of the scan range and the quoted percentages
// are normalised to an arbitrary point.
//
// The cause is structural: B increases in both factors, so it encodes
// "more plasticity is always better" and cannot express a window at all.
// The correction is a third, DECREASING factor - retained identity or
// safety. benefit = R*I has an interior optimum; dropping I restores the
// defect. demonstrate_error (section 7) shows both.
//
// SELF-CONTAINED: core Scilab only. ODE integration is RK4 with
// substeps, quadrature is composite Simpson, and calibration is bounded
// coordinate descent, so no module beyond the core is needed.
//
// Usage:
//   exec('reprogramming_predict.sce', -1);
//   scilab-cli -f reprogramming_predict.sce
//
// License: MIT
// =====================================================================

// ---------------------------------------------------------------------
// 0. NUMERICAL HELPERS
// ---------------------------------------------------------------------

function s = simpson(f, a, b, n, varargin)
    // Composite Simpson's rule; n forced odd. Extra args forwarded to f.
    if modulo(n, 2) == 0 then n = n + 1; end
    x = linspace(a, b, n);
    h = (b - a) / (n - 1);
    y = zeros(1, n);
    for i = 1:n
        y(i) = f(x(i), varargin(:));
    end
    s = h / 3 * (y(1) + y($) + 4 * sum(y(2:2:$-1)) + 2 * sum(y(3:2:$-2)));
endfunction

// =====================================================================
// 1. EXPOSURE
// =====================================================================

function p = exposure_params()
    p = struct('k_rel', 0.5, ..  // depot release rate, 1/day
               'k_e',   1.0, ..  // factor clearance rate, 1/day
               'k_on',  1.2, ..  // max progress rate, 1/day
               'K_E',   0.5, ..  // half-saturating factor concentration
               'k_off', 0.25);   // reversion rate of phi, 1/day
endfunction

function ds = exposure_rhs(t, s, p)
    M = s(1); E = s(2); phi = s(3);
    ds = [-p.k_rel*M; ..
           p.k_rel*M - p.k_e*E; ..
           p.k_on*E/(p.K_E + E) - p.k_off*phi];
endfunction

function [t, E, phi] = exposure_simulate(dose, cycles, period, T, p)
    // RK4 with substeps between output points.
    n_out = 400; nsub = 8;
    t = []; E = []; phi = [];
    s = [0; 0; 0];
    for c = 1:cycles
        s(1) = s(1) + dose;
        if c == cycles then
            span_end = T - (c-1)*period;
        else
            span_end = period;
        end
        if span_end <= 0 then break; end
        tt = linspace(0, span_end, n_out);
        Y = zeros(3, n_out); Y(:, 1) = s;
        for i = 1:n_out-1
            h = (tt(i+1) - tt(i)) / nsub; yi = Y(:, i); ti = tt(i);
            for k = 1:nsub
                k1 = exposure_rhs(ti,       yi,            p);
                k2 = exposure_rhs(ti + h/2, yi + h/2 * k1, p);
                k3 = exposure_rhs(ti + h/2, yi + h/2 * k2, p);
                k4 = exposure_rhs(ti + h,   yi + h   * k3, p);
                yi = yi + h/6 * (k1 + 2*k2 + 2*k3 + k4); ti = ti + h;
            end
            Y(:, i+1) = yi;
        end
        t = [t, tt + (c-1)*period]; E = [E, Y(2, :)]; phi = [phi, Y(3, :)];
        s = Y(:, $);
    end
endfunction

// =====================================================================
// 2. THE WINDOW
// =====================================================================

function p = window_params()
    p = struct('phi_R',   0.35, .. // exposure scale of rejuvenation
               'phi_50',  1.00, .. // exposure at half identity loss
               'h',       4.0,  .. // steepness of identity loss
               'lam0',    0.02, .. // hazard scale per cycle
               'phi_tox', 1.0,  .. // reference exposure for hazard
               'm_tox',   3.0);    // hazard exponent
endfunction

function y = window_rejuv(phi, p)
    y = 1 - exp(-phi / p.phi_R);
endfunction

function y = window_identity(phi, p)
    y = 1 ./ (1 + (phi / p.phi_50).^p.h);
endfunction

function y = window_benefit(phi, p)
    y = window_rejuv(phi, p) .* window_identity(phi, p);
endfunction

function y = window_hazard(phi, p)
    y = p.lam0 * (phi / p.phi_tox).^p.m_tox;
endfunction

function y = window_benefit_monotone(phi, p)
    // The DEFECTIVE form: no identity term. Kept to demonstrate the error.
    y = window_rejuv(phi, p);
endfunction

function [phi_star, b_star, interior] = window_optimum(p, phi_max, n)
    g = linspace(1e-6, phi_max, n);
    b = window_benefit(g, p);
    [b_star, i] = max(b);
    phi_star = g(i);
    interior = (i > 1) & (i < n);
endfunction

function [lo, hi] = window_band(p, frac, phi_max, n)
    g = linspace(1e-6, phi_max, n);
    b = window_benefit(g, p);
    ok = find(b >= frac * max(b));
    if isempty(ok) then
        lo = %nan; hi = %nan;
    else
        lo = g(ok(1)); hi = g(ok($));
    end
endfunction

// =====================================================================
// 3. MECHANICS: THE CARRIER IS NOT INERT
// =====================================================================

function p = mech_params()
    // Biphasic stiffness from the mechanism Song (2024) reports: G-actin
    // rises as the matrix softens, importin-9 is depleted on the softest
    // gels, and HAT1 nuclear delivery follows the product.
    //
    // CAVEAT (the review's own): the 20 kPa optimum is for BAM-driven
    // neuronal conversion, not OSKM, and comes from one research
    // programme. Treat it as a hypothesis to re-measure, not a constant.
    p = struct('E_g', 39.34, 'n_g', 4.933, 'E_i', 4.55, 'n_i', 0.554, ..
               'visco_gain', 0.35, 'topo_gain', 3.2);
endfunction

function y = mech_response(E, p)
    g  = 1 ./ (1 + (E / p.E_g).^p.n_g);
    i9 = (E / p.E_i).^p.n_i ./ (1 + (E / p.E_i).^p.n_i);
    y  = g .* i9;
endfunction

function y = mech_relative(E, p)
    grid = logspace(-1, 3, 20001);
    y = mech_response(E, p) / max(mech_response(grid, p));
endfunction

function E = mech_optimum(p)
    grid = logspace(-1, 3, 20001);
    [mx, i] = max(mech_response(grid, p));
    E = grid(i);
endfunction

function y = mech_visco(tau_relax_s, p)
    // Stress relaxation acts beyond elastic modulus (Wu 2025).
    y = 1 + p.visco_gain / (1 + tau_relax_s / 100);
endfunction

function y = mech_topo(phase, p)
    // Microgrooves lower an EARLY barrier only (Downing 2013): applying
    // this gain to the whole trajectory over-predicts.
    if phase == "early" then y = p.topo_gain; else y = 1.0; end
endfunction

function y = mech_total_gain(E, tau_relax_s, phase, p)
    y = mech_relative(E, p) * mech_visco(tau_relax_s, p) * mech_topo(phase, p);
endfunction

function d = mech_dlog(E, p)
    d = p.n_i / (1 + (E / p.E_i)^p.n_i) ..
      - p.n_g * (E / p.E_g)^p.n_g / (1 + (E / p.E_g)^p.n_g);
endfunction

function e = mech_sse(x, E_obs, rel_obs, E_peak)
    q = struct('E_g', exp(x(1)), 'n_g', exp(x(2)), 'E_i', exp(x(3)), ..
               'n_i', exp(x(4)), 'visco_gain', 0.35, 'topo_gain', 3.2);
    y = mech_response(E_obs, q); y = y / max(y);
    e = sum((y - rel_obs).^2) + 25 * mech_dlog(E_peak, q)^2;
endfunction

function p = mech_calibrate(p, E_obs, rel_obs, E_peak)
    // Bounded coordinate descent; reproduces a least-squares fit to
    // within 1e-15 SSE, with no optimisation module.
    x  = log([p.E_g, p.n_g, p.E_i, p.n_i]);
    lb = log([1, 0.2, 0.2, 0.1]);
    ub = log([500, 20, 200, 20]);
    best = mech_sse(x, E_obs, rel_obs, E_peak);
    step = [0.5 0.5 0.5 0.5];
    for sweep = 1:600
        improved = %f;
        for j = 1:4
            for s = [-1 1]
                xt = x;
                xt(j) = min(max(x(j) + s*step(j), lb(j)), ub(j));
                et = mech_sse(xt, E_obs, rel_obs, E_peak);
                if et < best - 1e-16 then
                    x = xt; best = et; improved = %t;
                end
            end
        end
        if ~improved then
            step = step / 2;
            if max(step) < 1e-12 then break; end
        end
    end
    p.E_g = exp(x(1)); p.n_g = exp(x(2));
    p.E_i = exp(x(3)); p.n_i = exp(x(4));
    mprintf("  calibrated: E_g=%.2f kPa n_g=%.3f E_i=%.2f kPa n_i=%.3f\n", ..
            p.E_g, p.n_g, p.E_i, p.n_i);
    mprintf("    optimum at %.2f kPa (target %g)\n", mech_optimum(p), E_peak);
endfunction

// =====================================================================
// 5. HOST
// =====================================================================

function g = host_modifier(injured, aged, nk_competent)
    // Injury and senescence are permissive through IL-6 (Mosteiro 2016);
    // NK cells remove partially reprogrammed cells (Melendez 2022).
    g = 1.0;
    if injured      then g = g * 1.8; end
    if aged         then g = g * 1.3; end
    if nk_competent then g = g * (1 - 0.45); end
endfunction

// =====================================================================
// 7. THE ERROR
// =====================================================================

function v = overlap_integrand(t, D, tauP, tauC)
    v = exp(-t / tauP) * (1 - exp(-(t - D) / tauC));
endfunction

function B = overlap_benefit(D, tauP, tauC, T)
    lo = max(0, D);
    if lo >= T then
        B = 0;
    else
        B = simpson(overlap_integrand, lo, T, 2001, D, tauP, tauC);
    end
endfunction

function demonstrate_error(tauP, tauC, T)
    offs = [-240 -120 -60 -28 -14 -7 0 7 14];
    n = size(offs, '*');
    v = zeros(1, n);
    for i = 1:n
        v(i) = overlap_benefit(offs(i), tauP, tauC, T);
    end
    ceiling = tauP * (1 - exp(-T / tauP));
    mprintf("  offset (d)      B        fraction of supremum\n");
    for i = 1:n
        mprintf("  %+8.0f   %8.4f        %.6f\n", offs(i), v(i), v(i)/ceiling);
    end
    mprintf("  analytic supremum tau_P*(1-exp(-T/tau_P)) = %.4f\n", ceiling);
    d = diff(v);
    mprintf("  strictly decreasing in offset: %d\n", bool2s(and(d < 0)));
    mprintf("  interior stationary point    : %d\n", ..
            bool2s(or(d(1:$-1) > 0 & d(2:$) < 0)));
    w = window_params();
    [ps, bs, interior] = window_optimum(w, 6, 60001);
    g = linspace(1e-6, 6, 60001);
    [mx, j] = max(window_benefit_monotone(g, w));
    mprintf("  corrected benefit R*I: optimum phi = %.3f (benefit %.3f), interior = %d\n", ..
            ps, bs, bool2s(interior));
    mprintf("  without the identity term: optimum at phi = %.3f (grid edge), interior = %d\n", ..
            g(j), bool2s((j > 1) & (j < size(g, '*'))));
endfunction

// =====================================================================
// DEMONSTRATION
// =====================================================================

bar70 = part("=", ones(1, 70));   // 70 "=" characters
mprintf("%s\n", bar70);
mprintf("YAMANAKA PARTIAL REPROGRAMMING - EXPOSURE PREDICTION (Scilab)\n");
mprintf("%s\n", bar70);

mprintf("\n[0] THE ERROR: is the published benefit functional optimisable?\n");
demonstrate_error(14, 7, 60);

w = window_params();
[phi_star, b_star, interior] = window_optimum(w, 6, 60001);
[lo, hi] = window_band(w, 0.5, 6, 60001);
mprintf("\n[1] Therapeutic window\n");
mprintf("    optimum exposure phi*       = %.3f (benefit %.3f, interior %d)\n", ..
        phi_star, b_star, bool2s(interior));
mprintf("    50%%-of-peak band            = [%.3f, %.3f]  (%.1fx wide)\n", lo, hi, hi/lo);
mprintf("    hazard at phi*              = %.4f /cycle\n", window_hazard(phi_star, w));
mprintf("    hazard at 2x phi*           = %.4f /cycle (%.0fx)\n", ..
        window_hazard(2*phi_star, w), ..
        window_hazard(2*phi_star, w)/window_hazard(phi_star, w));

m = mech_params();
m = mech_calibrate(m, [1 20 40], [0.45 1.0 0.55], 20);
mprintf("\n[2] Carrier mechanics (NOT inert)\n");
for E = [1 20 40]
    mprintf("    relative response at %2.0f kPa = %.3f\n", E, mech_relative(E, m));
end
mprintf("    a 1-vs-40 kPa two-point test would report ''stiffer is better''\n");
mprintf("    and miss the interior optimum entirely (Song 2024).\n");
mprintf("    viscoelastic gain, tau = 10 s = %.3f\n", mech_visco(10, m));
mprintf("    topography gain, early / late = %.2f / %.2f\n", ..
        mech_topo("early", m), mech_topo("late", m));

phi_meas = 1.0;
phi_true = phi_meas / mech_total_gain(20, 10, "early", m);
mprintf("\n[3] Gate 3: correcting a curve measured on that scaffold\n");
mprintf("    measured phi %.2f on a 20 kPa fast-relaxing grooved scaffold\n", phi_meas);
mprintf("    corresponds to factor-attributable phi %.3f\n", phi_true);
mprintf("    -> attributing all of it to dose overstates potency %.1f-fold\n", ..
        phi_meas/phi_true);

mprintf("\n[4] Host context (effective / delivered exposure)\n");
labels = ["young, healthy, NK-intact" "injured, NK-intact" ..
          "aged + injured, NK-intact" "aged + injured, NK-depleted"];
flags = [%f %f %t; %t %f %t; %t %t %t; %t %t %f];
for i = 1:4
    mprintf("    %-30s x%.2f\n", labels(i), ..
            host_modifier(flags(i,1), flags(i,2), flags(i,3)));
end

e = exposure_params();
mprintf("\n[5] Schedule at matched total dose 1.2 (hazard cap 0.01/cycle)\n");
mprintf("    cycles  dose   peak phi   benefit   hazard   feasible\n");
for c = 1:8
    dose = 1.2 / c;
    [tt, EE, pp] = exposure_simulate(dose, c, 10, 60, e);
    pk = max(pp);
    hz = window_hazard(pk, w);
    mprintf("    %6d  %.3f    %.3f     %.3f    %.4f    %d\n", ..
            c, dose, pk, window_benefit(pk, w), hz, bool2s(hz <= 0.01));
end

// ---- figures ----------------------------------------------------------
fig = figure();
fig.figure_size = [1000 760];

subplot(2, 2, 1);
Ds = linspace(-120, 28, 300);
Bv = zeros(1, 300);
for i = 1:300
    Bv(i) = overlap_benefit(Ds(i), 14, 7, 60);
end
plot(Ds, Bv, 'b-');
plot([-120 28], [1 1]*14*(1-exp(-60/14)), 'k:');
plot(-14, overlap_benefit(-14, 14, 7, 60), 'ro');
xtitle("Defective: monotone, no optimum", ..
       "factor restoration offset (d)", "benefit B");

subplot(2, 2, 2);
g = linspace(1e-4, 3, 1200);
plot(g, window_rejuv(g, w), 'g--');
plot(g, window_identity(g, w), 'k:');
plot(g, window_benefit(g, w), 'r-');
plot(phi_star, b_star, 'ro');
xtitle("Corrected: interior optimum", ..
       "accumulated exposure phi", "fraction");
legend(["rejuvenation R" "identity I" "benefit R x I"]);

subplot(2, 2, 3);
Es = logspace(log10(0.3), log10(60), 300);
rel = zeros(1, 300);
for i = 1:300
    rel(i) = mech_relative(Es(i), m);
end
plot(Es, rel, 'r-');
plot([1 20 40], [0.45 1.0 0.55], 'ro');
plot([1 40], [0.45 0.55], 'b-');
a = gca(); a.log_flags = "lnn";
xtitle("Carrier mechanics are biphasic", ..
       "substrate stiffness (kPa)", "relative conversion");

subplot(2, 2, 4);
cyc = [1 2 4]; dos = [1.2 0.6 0.3];
styles = ['b-' 'g--' 'r-.'];
for i = 1:3
    [tt, EE, pp] = exposure_simulate(dos(i), cyc(i), 10, 40, e);
    plot(tt, pp, styles(i));
end
plot([0 40], [lo lo], 'k:');
plot([0 40], [hi hi], 'k:');
xtitle("Equal total dose, different peak", "time (d)", "exposure phi");
legend(["1 x 1.2" "2 x 0.6" "4 x 0.3"]);

xs2png(fig, "reprogramming_prediction_scilab.png");
mprintf("\nFigure written: reprogramming_prediction_scilab.png\n");
mprintf("%s\n", bar70);
