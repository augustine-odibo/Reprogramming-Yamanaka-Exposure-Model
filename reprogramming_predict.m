function reprogramming_predict()
% REPROGRAMMING_PREDICT  Yamanaka-factor partial reprogramming as an
%                        exposure-control problem.
%
% Implements the framework in:
%   Odibo, A. "Why Yamanaka-Factor Rejuvenation Is A Biomaterials
%   Problem." (Review)
%
% Sections
%   1 exposure   : depot release -> free factor -> accumulated exposure phi
%   2 window     : Olova two-speed window; benefit = R(phi) * I(phi); hazard
%   3 mechanics  : biphasic stiffness (Song 2024) from its stated mechanism
%   4 gate 3     : correcting a curve measured on an active scaffold
%   5 host       : effective vs delivered exposure
%   6 schedule   : cycles vs dose under a hazard cap
%   7 error      : the monotonicity defect, demonstrated
%
% =====================================================================
% A STRUCTURAL ERROR THAT FUTURE PREDICTIVE MODELS MUST CORRECT
% =====================================================================
% The companion Pitt-Hopkins review scores scheduling with
%     B(D) = INT_0^T exp(-t/tau_P) * (1 - exp(-(t-D)/tau_C)) dt
% and reports an optimum 14 d before the enzyme. B HAS NO INTERIOR
% MAXIMUM: it is strictly decreasing in D, with supremum
% tau_P*(1-exp(-T/tau_P)) approached only as D -> -infinity. The
% "optimum" is an artefact of the scan range, and the quoted percentages
% are normalised to an arbitrary point.
%
% The cause is structural: B increases in both factors, so it encodes
% "more plasticity is always better" and cannot express a window at all.
% The correction is a third, DECREASING factor - retained identity or
% safety. benefit = R*I has an interior optimum; dropping I restores the
% defect. Run demonstrate_error (section 7) to see both.
%
% Requires base MATLAB only. ODE integration is RK4 with substeps,
% quadrature is composite Simpson, and calibration is bounded coordinate
% descent, so no toolbox is needed.
%
% Usage:   reprogramming_predict
% License: MIT

close all;
bar = repmat('=', 1, 70);
fprintf('%s\n', bar);
fprintf('YAMANAKA PARTIAL REPROGRAMMING - EXPOSURE PREDICTION\n');
fprintf('%s\n', bar);

%% ---- 7. the error, first ---------------------------------------------
fprintf('\n[0] THE ERROR: is the published benefit functional optimisable?\n');
demonstrate_error(14, 7, 60);

%% ---- 2. the window ----------------------------------------------------
w = window_params();
[phi_star, b_star, interior] = window_optimum(w, 6, 60001);
[lo, hi] = window_band(w, 0.5, 6, 60001);
fprintf('\n[1] Therapeutic window\n');
fprintf('    optimum exposure phi*       = %.3f (benefit %.3f, interior %d)\n', ...
    phi_star, b_star, interior);
fprintf('    50%%-of-peak band            = [%.3f, %.3f]  (%.1fx wide)\n', lo, hi, hi/lo);
fprintf('    hazard at phi*              = %.4f /cycle\n', window_hazard(phi_star, w));
fprintf('    hazard at 2x phi*           = %.4f /cycle (%.0fx)\n', ...
    window_hazard(2*phi_star, w), window_hazard(2*phi_star, w)/window_hazard(phi_star, w));

%% ---- 3. mechanics -----------------------------------------------------
m = mech_params();
m = mech_calibrate(m, [1 20 40], [0.45 1.0 0.55], 20);
fprintf('\n[2] Carrier mechanics (NOT inert)\n');
for E = [1 20 40]
    fprintf('    relative response at %2.0f kPa = %.3f\n', E, mech_relative(E, m));
end
fprintf('    a 1-vs-40 kPa two-point test would report "stiffer is better"\n');
fprintf('    and miss the interior optimum entirely (Song 2024).\n');
fprintf('    viscoelastic gain, tau = 10 s = %.3f\n', mech_visco(10, m));
fprintf('    topography gain, early / late = %.2f / %.2f\n', ...
    mech_topo('early', m), mech_topo('late', m));

%% ---- 4. gate 3 --------------------------------------------------------
phi_meas = 1.0;
phi_true = phi_meas / mech_total_gain(20, 10, 'early', m);
fprintf('\n[3] Gate 3: correcting a curve measured on that scaffold\n');
fprintf('    measured phi %.2f on a 20 kPa fast-relaxing grooved scaffold\n', phi_meas);
fprintf('    corresponds to factor-attributable phi %.3f\n', phi_true);
fprintf('    -> attributing all of it to dose overstates potency %.1f-fold\n', ...
    phi_meas/phi_true);

%% ---- 5. host ----------------------------------------------------------
fprintf('\n[4] Host context (effective / delivered exposure)\n');
labels = {'young, healthy, NK-intact', 'injured, NK-intact', ...
          'aged + injured, NK-intact', 'aged + injured, NK-depleted'};
flags = [0 0 1; 1 0 1; 1 1 1; 1 1 0];   % injured, aged, nk_competent
for i = 1:4
    fprintf('    %-30s x%.2f\n', labels{i}, ...
        host_modifier(flags(i,1), flags(i,2), flags(i,3)));
end

%% ---- 6. schedule ------------------------------------------------------
e = exposure_params();
fprintf('\n[5] Schedule at matched total dose 1.2 (hazard cap 0.01/cycle)\n');
fprintf('    cycles  dose   peak phi   benefit   hazard   feasible\n');
for c = 1:8
    dose = 1.2 / c;
    [~, ~, phi] = exposure_simulate(dose, c, 10, 60, e);
    pk = max(phi);
    hz = window_hazard(pk, w);
    fprintf('    %6d  %.3f    %.3f     %.3f    %.4f    %d\n', ...
        c, dose, pk, window_benefit(pk, w), hz, hz <= 0.01);
end

%% ---- figure -----------------------------------------------------------
figure('Position', [80 80 1000 760], 'Color', 'w');

subplot(2,2,1); hold on; box off;
Ds = linspace(-120, 28, 300);
Bv = arrayfun(@(D) overlap_benefit(D, 14, 7, 60), Ds);
plot(Ds, Bv, 'LineWidth', 2, 'Color', [0.69 0.49 0.31]);
plot([-120 28], [1 1]*14*(1-exp(-60/14)), ':', 'Color', [.5 .5 .5]);
plot(-14, overlap_benefit(-14, 14, 7, 60), 'o', 'MarkerFaceColor', [0.70 0.09 0.17], ...
     'MarkerEdgeColor', 'none', 'MarkerSize', 7);
xlabel('factor restoration offset (d)'); ylabel('benefit B');
title('Defective: monotone, no optimum');

subplot(2,2,2); hold on; box off;
g = linspace(1e-4, 3, 1200);
plot(g, window_rejuv(g, w), '--', 'LineWidth', 1.4);
plot(g, window_identity(g, w), ':', 'LineWidth', 1.4);
plot(g, window_benefit(g, w), 'LineWidth', 2, 'Color', [0.70 0.09 0.17]);
plot(phi_star, b_star, 'o', 'MarkerFaceColor', [0.70 0.09 0.17], 'MarkerEdgeColor', 'none');
legend({'rejuvenation R', 'identity I', 'benefit R x I'}, 'Box', 'off', 'FontSize', 8);
xlabel('accumulated exposure \phi'); ylabel('fraction');
title('Corrected: interior optimum');

subplot(2,2,3); hold on; box off;
Es = logspace(log10(0.3), log10(60), 300);
plot(Es, arrayfun(@(E) mech_relative(E, m), Es), 'LineWidth', 2, 'Color', [0.70 0.09 0.17]);
plot([1 20 40], [0.45 1.0 0.55], 'o', 'MarkerFaceColor', 'w', 'Color', [0.70 0.09 0.17]);
plot([1 40], [0.45 0.55], 'Color', [0.69 0.49 0.31]);
set(gca, 'XScale', 'log');
xlabel('substrate stiffness (kPa)'); ylabel('relative conversion');
title('Carrier mechanics are biphasic');

subplot(2,2,4); hold on; box off;
patch([0 40 40 0], [lo lo hi hi], [0.70 0.09 0.17], 'FaceAlpha', 0.10, 'EdgeColor', 'none');
cyc = [1 2 4]; dos = [1.2 0.6 0.3]; lg = {};
for i = 1:3
    [t, ~, phi] = exposure_simulate(dos(i), cyc(i), 10, 40, e);
    plot(t, phi, 'LineWidth', 1.6);
    lg{end+1} = sprintf('%d x %.1f', cyc(i), dos(i)); %#ok<AGROW>
end
legend(lg, 'Box', 'off', 'FontSize', 8);
xlabel('time (d)'); ylabel('exposure \phi');
title('Equal total dose, different peak');

if exist('exportgraphics', 'file') == 2
    exportgraphics(gcf, 'reprogramming_prediction_matlab.png', 'Resolution', 200);
else
    print(gcf, 'reprogramming_prediction_matlab.png', '-dpng', '-r200');
end
fprintf('\nFigure written: reprogramming_prediction_matlab.png\n');
fprintf('%s\n', bar);
end

% =====================================================================
% 1. EXPOSURE
% =====================================================================
function p = exposure_params()
p = struct('k_rel', 0.5, 'k_e', 1.0, 'k_on', 1.2, 'K_E', 0.5, 'k_off', 0.25);
end

function ds = exposure_rhs(~, s, p)
M = s(1); E = s(2); phi = s(3);
ds = [-p.k_rel*M;
       p.k_rel*M - p.k_e*E;
       p.k_on*E/(p.K_E + E) - p.k_off*phi];
end

function [t, E, phi] = exposure_simulate(dose, cycles, period, T, p)
% RK4 with substeps. No toolbox needed.
n_out = 400; nsub = 8;
t = []; E = []; phi = [];
s = [0; 0; 0];
for c = 1:cycles
    s(1) = s(1) + dose;
    span_end = period;
    if c == cycles, span_end = T - (c-1)*period; end
    if span_end <= 0, break; end
    tt = linspace(0, span_end, n_out);
    Y = zeros(3, n_out); Y(:,1) = s;
    for i = 1:n_out-1
        h = (tt(i+1) - tt(i)) / nsub; yi = Y(:,i); ti = tt(i);
        for k = 1:nsub
            k1 = exposure_rhs(ti,       yi,            p);
            k2 = exposure_rhs(ti + h/2, yi + h/2 * k1, p);
            k3 = exposure_rhs(ti + h/2, yi + h/2 * k2, p);
            k4 = exposure_rhs(ti + h,   yi + h   * k3, p);
            yi = yi + h/6 * (k1 + 2*k2 + 2*k3 + k4); ti = ti + h;
        end
        Y(:,i+1) = yi;
    end
    t = [t, tt + (c-1)*period]; E = [E, Y(2,:)]; phi = [phi, Y(3,:)]; %#ok<AGROW>
    s = Y(:,end);
end
end

% =====================================================================
% 2. THE WINDOW
% =====================================================================
function p = window_params()
p = struct('phi_R', 0.35, 'phi_50', 1.00, 'h', 4.0, ...
           'lam0', 0.02, 'phi_tox', 1.0, 'm_tox', 3.0);
end

function y = window_rejuv(phi, p),    y = 1 - exp(-phi / p.phi_R); end
function y = window_identity(phi, p), y = 1 ./ (1 + (phi / p.phi_50).^p.h); end
function y = window_benefit(phi, p),  y = window_rejuv(phi, p) .* window_identity(phi, p); end
function y = window_hazard(phi, p),   y = p.lam0 * (phi / p.phi_tox).^p.m_tox; end

function y = window_benefit_monotone(phi, p)
% The DEFECTIVE form: no identity term. Kept to demonstrate the error.
y = window_rejuv(phi, p);
end

function [phi_star, b_star, interior] = window_optimum(p, phi_max, n)
g = linspace(1e-6, phi_max, n);
b = window_benefit(g, p);
[b_star, i] = max(b);
phi_star = g(i);
interior = (i > 1) && (i < n);
end

function [lo, hi] = window_band(p, frac, phi_max, n)
g = linspace(1e-6, phi_max, n);
b = window_benefit(g, p);
ok = find(b >= frac * max(b));
if isempty(ok), lo = NaN; hi = NaN; else, lo = g(ok(1)); hi = g(ok(end)); end
end

% =====================================================================
% 3. MECHANICS
% =====================================================================
function p = mech_params()
p = struct('E_g', 39.34, 'n_g', 4.933, 'E_i', 4.55, 'n_i', 0.554, ...
           'visco_gain', 0.35, 'topo_gain', 3.2);
end

function y = mech_response(E, p)
g  = 1 ./ (1 + (E / p.E_g).^p.n_g);
i9 = (E / p.E_i).^p.n_i ./ (1 + (E / p.E_i).^p.n_i);
y  = g .* i9;
end

function y = mech_relative(E, p)
grid = logspace(-1, 3, 20001);
y = mech_response(E, p) / max(mech_response(grid, p));
end

function E = mech_optimum(p)
grid = logspace(-1, 3, 20001);
[~, i] = max(mech_response(grid, p));
E = grid(i);
end

function y = mech_visco(tau_relax_s, p)
y = 1 + p.visco_gain / (1 + tau_relax_s / 100);
end

function y = mech_topo(phase, p)
% Microgrooves lower an EARLY barrier only (Downing 2013): applying this
% gain to the whole trajectory over-predicts.
if strcmp(phase, 'early'), y = p.topo_gain; else, y = 1.0; end
end

function y = mech_total_gain(E, tau_relax_s, phase, p)
y = mech_relative(E, p) * mech_visco(tau_relax_s, p) * mech_topo(phase, p);
end

function d = mech_dlog(E, p)
d = p.n_i / (1 + (E / p.E_i)^p.n_i) ...
  - p.n_g * (E / p.E_g)^p.n_g / (1 + (E / p.E_g)^p.n_g);
end

function e = mech_sse(x, E_obs, rel_obs, E_peak)
q = struct('E_g', exp(x(1)), 'n_g', exp(x(2)), 'E_i', exp(x(3)), 'n_i', exp(x(4)), ...
           'visco_gain', 0.35, 'topo_gain', 3.2);
y = mech_response(E_obs, q); y = y / max(y);
e = sum((y - rel_obs).^2) + 25 * mech_dlog(E_peak, q)^2;
end

function p = mech_calibrate(p, E_obs, rel_obs, E_peak)
% Bounded coordinate descent; no Optimization Toolbox required.
x = log([p.E_g, p.n_g, p.E_i, p.n_i]);
lb = log([1, 0.2, 0.2, 0.1]); ub = log([500, 20, 200, 20]);
best = mech_sse(x, E_obs, rel_obs, E_peak);
step = [0.5 0.5 0.5 0.5];
for sweep = 1:600
    improved = false;
    for j = 1:4
        for s = [-1 1]
            xt = x; xt(j) = min(max(x(j) + s*step(j), lb(j)), ub(j));
            et = mech_sse(xt, E_obs, rel_obs, E_peak);
            if et < best - 1e-16, x = xt; best = et; improved = true; end
        end
    end
    if ~improved
        step = step / 2;
        if max(step) < 1e-12, break; end
    end
end
p.E_g = exp(x(1)); p.n_g = exp(x(2)); p.E_i = exp(x(3)); p.n_i = exp(x(4));
fprintf('  calibrated: E_g=%.2f kPa n_g=%.3f E_i=%.2f kPa n_i=%.3f\n', ...
    p.E_g, p.n_g, p.E_i, p.n_i);
fprintf('    optimum at %.2f kPa (target %g)\n', mech_optimum(p), E_peak);
end

% =====================================================================
% 5. HOST
% =====================================================================
function g = host_modifier(injured, aged, nk_competent)
% Injury and senescence are permissive through IL-6 (Mosteiro 2016);
% NK cells remove partially reprogrammed cells (Melendez 2022).
g = 1.0;
if injured,      g = g * 1.8;  end
if aged,         g = g * 1.3;  end
if nk_competent, g = g * (1 - 0.45); end
end

% =====================================================================
% 7. THE ERROR
% =====================================================================
function v = overlap_integrand(t, D, tauP, tauC)
v = exp(-t / tauP) * (1 - exp(-(t - D) / tauC));
end

function s = simpson(f, a, b, n, varargin)
if mod(n, 2) == 0, n = n + 1; end
x = linspace(a, b, n); h = (b - a) / (n - 1);
y = zeros(1, n);
for i = 1:n, y(i) = f(x(i), varargin{:}); end
s = h/3 * (y(1) + y(end) + 4*sum(y(2:2:end-1)) + 2*sum(y(3:2:end-2)));
end

function B = overlap_benefit(D, tauP, tauC, T)
lo = max(0, D);
if lo >= T, B = 0; return; end
B = simpson(@overlap_integrand, lo, T, 2001, D, tauP, tauC);
end

function demonstrate_error(tauP, tauC, T)
offs = [-240 -120 -60 -28 -14 -7 0 7 14];
v = arrayfun(@(D) overlap_benefit(D, tauP, tauC, T), offs);
ceiling = tauP * (1 - exp(-T / tauP));
fprintf('  offset (d)      B        fraction of supremum\n');
for i = 1:numel(offs)
    fprintf('  %+8.0f   %8.4f        %.6f\n', offs(i), v(i), v(i)/ceiling);
end
fprintf('  analytic supremum tau_P*(1-exp(-T/tau_P)) = %.4f\n', ceiling);
fprintf('  strictly decreasing in offset: %d\n', all(diff(v) < 0));
d = diff(v);
fprintf('  interior stationary point    : %d\n', any(d(1:end-1) > 0 & d(2:end) < 0));
w = window_params();
[ps, bs, interior] = window_optimum(w, 6, 60001);
g = linspace(1e-6, 6, 60001);
[~, j] = max(window_benefit_monotone(g, w));
fprintf('  corrected benefit R*I: optimum phi = %.3f (benefit %.3f), interior = %d\n', ...
    ps, bs, interior);
fprintf('  without the identity term: optimum at phi = %.3f (grid edge), interior = %d\n', ...
    g(j), (j > 1) && (j < numel(g)));
end
