"""
MC² vs SAA on the Farmer Problem
==================================
max -k*x + E[143*y1 + 60*y2]
s.t. y1+y2 <= x, 110y1+30y2 <= ω1, 120y1+210y2 <= ω2, y1,y2 >= 0
ω1 ~ U(3000,5000), ω2 ~ U(10000,20000)

MC² uses hit-and-run Boltzmann sampling on the recourse polytope.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)


def solve_lp_analytical(x, o1, o2):
    """Solve 2-var recourse LP by vertex enumeration. Vectorized."""
    candidates = []
    # (max_y1, 0)
    y1 = np.minimum(x, np.minimum(o1/110, o2/120))
    candidates.append((np.maximum(y1, 0), np.zeros_like(o1)))
    # (0, max_y2)
    y2 = np.minimum(x, np.minimum(o1/30, o2/210))
    candidates.append((np.zeros_like(o1), np.maximum(y2, 0)))
    # c1∩c2
    y1 = (o1 - 30*x) / 80; y2 = (110*x - o1) / 80
    candidates.append((y1, y2))
    # c1∩c3
    y1 = (210*x - o2) / 90; y2 = (o2 - 120*x) / 90
    candidates.append((y1, y2))
    # c2∩c3: det = 110*210 - 30*120 = 19500
    y1 = (210*o1 - 30*o2) / 19500; y2 = (110*o2 - 120*o1) / 19500
    candidates.append((y1, y2))

    best = np.zeros_like(o1, dtype=float)
    for y1c, y2c in candidates:
        ok = (y1c >= -1e-8) & (y2c >= -1e-8) & \
             (y1c + y2c <= x + 1e-8) & \
             (110*y1c + 30*y2c <= o1 + 1e-8) & \
             (120*y1c + 210*y2c <= o2 + 1e-8)
        obj = np.where(ok, 143*np.maximum(y1c,0) + 60*np.maximum(y2c,0), -np.inf)
        best = np.maximum(best, obj)
    return best


def mc2_hitrun(x, o1, o2, kappa, n_iter):
    """
    MC² via hit-and-run Boltzmann sampling on the recourse polytope.
    For each scenario, samples from π(y) ∝ exp(κ(143y₁+60y₂)) on the
    feasible set using random-direction steps with truncated exponential moves.
    Returns the best objective found per scenario.
    """
    N = len(o1)
    y1 = np.full(N, min(x*0.1, 5.0))
    y2 = np.full(N, min(x*0.1, 5.0))
    best_obj = np.zeros(N)

    for it in range(n_iter):
        theta = np.random.uniform(0, 2*np.pi, N)
        d1, d2 = np.cos(theta), np.sin(theta)

        t_lo = np.full(N, -1e15)
        t_hi = np.full(N, 1e15)

        # Constraints: a*t <= slack
        for a, slack in [(-d1, y1), (-d2, y2),
                         (d1+d2, x-y1-y2),
                         (110*d1+30*d2, o1-110*y1-30*y2),
                         (120*d1+210*d2, o2-120*y1-210*y2)]:
            pos = a > 1e-15
            neg = a < -1e-15
            safe_a_pos = np.where(pos, a, 1.0)
            safe_a_neg = np.where(neg, a, -1.0)
            t_hi = np.where(pos, np.minimum(t_hi, slack/safe_a_pos), t_hi)
            t_lo = np.where(neg, np.maximum(t_lo, slack/safe_a_neg), t_lo)

        valid = t_hi > t_lo + 1e-12
        span = np.maximum(t_hi - t_lo, 1e-20)

        # Objective along line: rate*t where rate = κ(143d₁+60d₂)
        rate = kappa * (143*d1 + 60*d2)
        u = np.random.uniform(size=N)
        abs_rate = np.abs(rate)
        exp_arg = np.clip(abs_rate * span, 0, 500)

        # rate > 0: TruncExp concentrates near t_hi
        pos_r = (rate > 1e-10) & valid
        t_val = np.where(pos_r,
            t_hi - np.log(np.maximum(u + (1-u)*np.exp(-exp_arg), 1e-300))
                  / np.maximum(rate, 1e-10),
            0.0)

        # rate < 0: TruncExp concentrates near t_lo
        neg_r = (rate < -1e-10) & valid
        neg_abs = np.maximum(-rate, 1e-10)
        t_val = np.where(neg_r,
            t_lo + np.log(np.maximum(u + (1-u)*np.exp(-exp_arg), 1e-300))
                  / neg_abs,
            t_val)

        # rate ≈ 0: uniform
        zero_r = (np.abs(rate) <= 1e-10) & valid
        t_val = np.where(zero_r, t_lo + u * span, t_val)

        t_val = np.where(valid, np.clip(t_val, t_lo, t_hi), 0.0)

        y1 = np.where(valid, np.maximum(y1 + t_val * d1, 0), y1)
        y2 = np.where(valid, np.maximum(y2 + t_val * d2, 0), y2)

        obj = 143*y1 + 60*y2
        best_obj = np.maximum(best_obj, obj)

    return best_obj


# ── Reference solution ──
print("Computing reference solution...")
cost_k = 1.5
x_grid = np.arange(10, 100, 2.0)
np.random.seed(999)
N_ref = 20000
o1_ref = np.random.uniform(3000, 5000, N_ref)
o2_ref = np.random.uniform(10000, 20000, N_ref)

true_objs = np.array([
    -cost_k*xv + np.mean(solve_lp_analytical(xv, o1_ref, o2_ref))
    for xv in x_grid
])
x_opt = x_grid[np.argmax(true_objs)]
obj_opt = true_objs.max()
print(f"x* ≈ {x_opt:.0f}, objective ≈ {obj_opt:.1f}")

# ── Comparison ──
print("\nComparing MC² vs SAA...")
N_scenarios = [10, 25, 50, 100, 200]
x_candidates = np.linspace(20, 98, 10)
n_reps = 20
kappa = 10.0
n_iter = 200

mc2_res = {N: [] for N in N_scenarios}
saa_res = {N: [] for N in N_scenarios}

for N in N_scenarios:
    for rep in range(n_reps):
        o1 = np.random.uniform(3000, 5000, N)
        o2 = np.random.uniform(10000, 20000, N)

        best_mc2 = -np.inf
        best_saa = -np.inf
        for xv in x_candidates:
            mc2_obj = np.mean(mc2_hitrun(xv, o1, o2, kappa, n_iter)) - cost_k*xv
            saa_obj = np.mean(solve_lp_analytical(xv, o1, o2)) - cost_k*xv
            best_mc2 = max(best_mc2, mc2_obj)
            best_saa = max(best_saa, saa_obj)

        mc2_res[N].append(best_mc2)
        saa_res[N].append(best_saa)

    print(f"  N={N:4d}: MC²={np.mean(mc2_res[N]):8.1f}  SAA={np.mean(saa_res[N]):8.1f}")

# ── Table ──
print("\n" + "="*70)
print(f"{'N scen':<10} {'MC² mean':<12} {'MC² SE':<10} {'SAA mean':<12} {'SAA SE':<10}")
print("-"*70)
for N in N_scenarios:
    mm = np.mean(mc2_res[N]); ms = np.std(mc2_res[N])/np.sqrt(n_reps)
    sm = np.mean(saa_res[N]); ss = np.std(saa_res[N])/np.sqrt(n_reps)
    print(f"{N:<10} {mm:<12.1f} {ms:<10.1f} {sm:<12.1f} {ss:<10.1f}")
print(f"{'True opt':<10} {obj_opt:<12.1f}")

# ── Figure ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (a) Objective vs N
ax = axes[0]
mc2_m = [np.mean(mc2_res[N]) for N in N_scenarios]
mc2_s = [1.96*np.std(mc2_res[N])/np.sqrt(n_reps) for N in N_scenarios]
saa_m = [np.mean(saa_res[N]) for N in N_scenarios]
saa_s = [1.96*np.std(saa_res[N])/np.sqrt(n_reps) for N in N_scenarios]

ax.errorbar(N_scenarios, mc2_m, yerr=mc2_s, marker='o', lw=2, capsize=4, label='MC$^2$')
ax.errorbar(N_scenarios, saa_m, yerr=saa_s, marker='s', lw=2, capsize=4, label='SAA')
ax.axhline(y=obj_opt, color='gray', ls='--', lw=1.5, label='True optimum')
ax.set_xlabel('Number of scenarios $N$', fontsize=12)
ax.set_ylabel('Estimated optimal objective', fontsize=12)
ax.set_title('(a) MC$^2$ vs SAA', fontsize=13)
ax.legend(fontsize=11)
ax.set_xscale('log')

# (b) Single-scenario convergence with hit-and-run
ax = axes[1]
o1d, o2d = np.array([4000.0]), np.array([15000.0])
lp_v = float(solve_lp_analytical(x_opt, o1d, o2d)[0])
for kv in [1, 10, 50, 200]:
    np.random.seed(77)
    y1v, y2v = 5.0, 5.0
    trace = []
    for g in range(200):
        theta = np.random.uniform(0, 2*np.pi)
        d1, d2 = np.cos(theta), np.sin(theta)
        t_lo_v, t_hi_v = -1e15, 1e15
        for a, slack in [(-d1, y1v), (-d2, y2v),
                         (d1+d2, x_opt-y1v-y2v),
                         (110*d1+30*d2, o1d[0]-110*y1v-30*y2v),
                         (120*d1+210*d2, o2d[0]-120*y1v-210*y2v)]:
            if a > 1e-15:
                t_hi_v = min(t_hi_v, slack/a)
            elif a < -1e-15:
                t_lo_v = max(t_lo_v, slack/a)
        if t_hi_v <= t_lo_v + 1e-12:
            trace.append(143*y1v + 60*y2v)
            continue
        rate = kv * (143*d1 + 60*d2)
        span = t_hi_v - t_lo_v
        u = np.random.uniform()
        if rate > 1e-10:
            tv = t_hi_v - np.log(max(u + (1-u)*np.exp(-min(rate*span, 500)), 1e-300)) / rate
        elif rate < -1e-10:
            tv = t_lo_v + np.log(max(u + (1-u)*np.exp(-min(-rate*span, 500)), 1e-300)) / (-rate)
        else:
            tv = t_lo_v + u * span
        tv = max(t_lo_v, min(tv, t_hi_v))
        y1v = max(y1v + tv * d1, 0)
        y2v = max(y2v + tv * d2, 0)
        trace.append(143*y1v + 60*y2v)
    ax.plot(np.arange(1, len(trace)+1), trace, lw=1.2,
            label=f'$\\kappa={kv}$', alpha=0.8)
ax.axhline(y=lp_v, color='gray', ls='--', lw=1.5, label='LP optimum')
ax.set_xlabel('Hit-and-run iteration', fontsize=12)
ax.set_ylabel('Objective $143y_1 + 60y_2$', fontsize=12)
ax.set_title(f'(b) MC$^2$ convergence ($x={x_opt:.0f}$)', fontsize=13)
ax.set_xscale('log')
ax.legend(fontsize=10, ncol=2)

plt.tight_layout()
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/farmer_comparison.pdf', bbox_inches='tight')
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/farmer_comparison.png', dpi=150, bbox_inches='tight')
print("\nFigure saved to fig/farmer_comparison.pdf")
