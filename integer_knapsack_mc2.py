"""
MC² Integer Programming: 0-1 Knapsack
=======================================
  maximize   Σ_j v_j x_j
  subject to Σ_j w_j x_j ≤ W,   x_j ∈ {0, 1}

Penalised Boltzmann:
  π_κ(x) ∝ exp( κ · [Σ v_j x_j - M · max(Σ w_j x_j - W, 0)] )

As κ → ∞, the Boltzmann mean E_κ[x_j] → I(x*_j = 1), i.e., the posterior
probability of each item equals its indicator in the DP-optimal solution.
This is the integer-programming analogue of the Pincus LP result.

MC² Gibbs: sequential coordinate updates with κ-annealing schedule
  κ(t) = κ_start + (κ_final - κ_start) · min(t / T_anneal, 1)

Figure:
  (a) E_κ[x_j] vs κ: each item's Boltzmann probability converges to DP indicator
  (b) Objective trace: annealed κ finds optimum, fixed high κ gets stuck
"""

import math, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Problem data ──────────────────────────────────────────────────────────────

def make_knapsack(n=15, seed=42):
    rng = np.random.RandomState(seed)
    v = rng.randint(1, 30, size=n).astype(float)
    w = rng.randint(1, 20, size=n).astype(float)
    W = 0.4 * w.sum()
    return v, w, W

# ── Exact DP ──────────────────────────────────────────────────────────────────

def knapsack_dp(v, w, W):
    n   = len(v)
    W_i = int(math.floor(W))
    dp  = np.zeros((n+1, W_i+1))
    for j in range(n):
        wj = int(w[j])
        dp[j+1] = dp[j].copy()
        if wj <= W_i:
            dp[j+1, wj:] = np.maximum(dp[j+1, wj:], dp[j, :W_i+1-wj] + v[j])
    x = np.zeros(n, dtype=int); cap = W_i
    for j in range(n-1, -1, -1):
        wj = int(w[j])
        if cap >= wj and dp[j+1, cap] == dp[j, cap-wj] + v[j]:
            x[j] = 1; cap -= wj
    return dp[n, W_i], x

# ── MC² sequential Gibbs with κ-annealing ────────────────────────────────────

def mc2_knapsack(v, w, W, kappa_final, n_sweeps=2000, M=1e4,
                 kappa_start=0.01, anneal_frac=0.6, seed=0):
    """
    Sequential coordinate Gibbs for 0-1 knapsack with κ-annealing.
    Returns:
      best_x     : best feasible x found
      best_val   : its objective value
      x_samples  : binary matrix (n_sweeps × n) of chain states
      kappa_sched: κ value used at each sweep
    """
    n = len(v)
    rng = np.random.RandomState(seed)
    T_anneal = max(int(anneal_frac * n_sweeps), 1)

    # Greedy init: sort by value-to-weight ratio
    x = np.zeros(n)
    cap = W
    for j in np.argsort(-v / w):
        if w[j] <= cap:
            x[j] = 1.0; cap -= w[j]

    best_val = float(v @ x)
    best_x   = x.copy()
    x_samples = np.zeros((n_sweeps, n))
    kappa_sched = np.zeros(n_sweeps)

    for sweep in range(n_sweeps):
        t = min(sweep / T_anneal, 1.0)
        kappa = kappa_start + (kappa_final - kappa_start) * t
        kappa_sched[sweep] = kappa

        S = float(w @ x)
        for j in rng.permutation(n):
            s_minus = S - w[j] * x[j]
            exc1 = max(s_minus + w[j] - W, 0.0)
            exc0 = max(s_minus         - W, 0.0)
            log_r = kappa * (v[j] - M * (exc1 - exc0))
            log_r = max(-500.0, min(500.0, log_r))
            x[j] = 1.0 if rng.uniform() < 1.0 / (1.0 + math.exp(-log_r)) else 0.0
            S = s_minus + w[j] * x[j]

        x_samples[sweep] = x
        if float(w @ x) <= W + 1e-9:
            val = float(v @ x)
            if val > best_val:
                best_val = val; best_x = x.copy()

    return best_x, best_val, x_samples, kappa_sched

# ── Experiment ────────────────────────────────────────────────────────────────

print("MC² 0-1 Knapsack (n=15 items)")
v, w, W = make_knapsack(n=15, seed=42)
dp_val, dp_x = knapsack_dp(v, w, W)
print(f"  DP optimum: {dp_val:.0f}  (items in: {np.where(dp_x)[0].tolist()})")
print(f"  Capacity W = {W:.1f},  total weight = {w.sum():.1f}")

# ── Panel (a): E_κ[x_j] vs κ  (ANNEALED chains) ─────────────────────────────
# For each κ_final, run annealed chain from 0.01 → κ_final.
# Average over last 40% of sweeps (equilibrating at κ_final).
kappa_vals_a = [0.1, 0.5, 1.0, 2.0]
probs = np.zeros((len(kappa_vals_a), len(v)))

print("\nComputing E_κ[x_j] with annealing...")
for ki, kf in enumerate(kappa_vals_a):
    # Average over 5 chains
    p_acc = np.zeros(len(v))
    for seed in range(5):
        _, _, samps, _ = mc2_knapsack(v, w, W, kappa_final=kf, n_sweeps=3000,
                                       M=1e4, kappa_start=0.01,
                                       anneal_frac=0.6, seed=seed*17)
        burn = int(0.6 * 3000)   # use only post-annealing phase
        p_acc += samps[burn:].mean(axis=0)
    probs[ki] = p_acc / 5
    print(f"  κ={kf:5.1f}:  E[x_j] = {np.round(probs[ki],2)}")

# ── Panel (b): Objective trace with/without annealing ────────────────────────
print("\nRunning annealed vs fixed κ (single run demo)...")
_, bv_a, _, _ = mc2_knapsack(v, w, W, kappa_final=1, n_sweeps=2000,
                               M=1e4, kappa_start=0.01, seed=7)
_, bv_f, _, _ = mc2_knapsack(v, w, W, kappa_final=1, n_sweeps=2000,
                               M=1e4, kappa_start=1.0, seed=7)
print(f"  Annealed: best={bv_a:.0f}, match={bv_a==dp_val}")
print(f"  Fixed:    best={bv_f:.0f}, match={bv_f==dp_val}")

# Success rate at best κ (quick: 20 runs × 1 chain, n_sweeps=2000)
print("\nSuccess rates (20 runs, sequential Gibbs with annealing)...")
kappa_test = [1, 2, 5, 10]
sr = {}
for kf in kappa_test:
    hits = 0
    for seed in range(20):
        _, bv, _, _ = mc2_knapsack(v, w, W, kappa_final=kf, n_sweeps=2000,
                                    M=1e4, kappa_start=0.01, seed=seed)
        if bv == dp_val: hits += 1
    sr[kf] = hits / 20
    print(f"  κ_final={kf:2d}: {hits}/20 = {100*hits/20:.0f}%")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# (a) Boltzmann probabilities
ax = axes[0]
in_opt  = np.where(dp_x == 1)[0]
out_opt = np.where(dp_x == 0)[0]
for j in in_opt:
    ax.plot(kappa_vals_a, probs[:, j], 'b-o', ms=4, lw=1.2, alpha=0.7)
for j in out_opt:
    ax.plot(kappa_vals_a, probs[:, j], 'r--s', ms=4, lw=1.0, alpha=0.5)
# Legend proxies
ax.plot([], [], 'b-o', ms=5, label=r'$x^*_j = 1$ (in optimum)')
ax.plot([], [], 'r--s', ms=5, label=r'$x^*_j = 0$ (out of optimum)')
ax.axhline(1.0, color='blue',  ls=':', lw=0.8, alpha=0.4)
ax.axhline(0.0, color='red',   ls=':', lw=0.8, alpha=0.4)
ax.set_xscale('log')
ax.set_xlabel(r'$\kappa$', fontsize=12)
ax.set_ylabel(r'$E_\kappa[x_j]$', fontsize=12)
ax.set_title(r'(a) Boltzmann probability $E_\kappa[x_j]$ → DP indicator',
             fontsize=12)
ax.legend(fontsize=10, loc='center right')
ax.set_ylim(-0.05, 1.05)

# (b) Success rate: annealed vs fixed, grouped bar chart
ax = axes[1]
kf_list = sorted(sr.keys())
x_pos   = np.arange(len(kf_list))
# Success rates for fixed κ (0% by construction — reconfirm quickly)
sr_fixed = {}
for kf in kf_list:
    hits = 0
    for seed in range(20):
        _, bv, _, _ = mc2_knapsack(v, w, W, kappa_final=kf, n_sweeps=2000,
                                    M=1e4, kappa_start=kf, seed=seed)
        if bv == dp_val: hits += 1
    sr_fixed[kf] = hits / 20

w_bar = 0.35
bars_a = ax.bar(x_pos - w_bar/2, [100*sr[k]       for k in kf_list], width=w_bar,
                color='#1f77b4', edgecolor='black', lw=0.8, label='Annealed')
bars_f = ax.bar(x_pos + w_bar/2, [100*sr_fixed[k] for k in kf_list], width=w_bar,
                color='#d62728', alpha=0.75, edgecolor='black', lw=0.8, label=r'Fixed $\kappa$')
ax.set_xticks(x_pos)
ax.set_xticklabels([str(k) for k in kf_list])
ax.set_xlabel(r'$\kappa_{\rm final}$', fontsize=12)
ax.set_ylabel('Success rate (%)', fontsize=12)
ax.set_title(r'(b) Recovery of DP optimum (20 runs, $n=15$)', fontsize=12)
ax.set_ylim(0, 110)
ax.legend(fontsize=10)
for bar in bars_a:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, h + 2, f'{h:.0f}%',
                ha='center', va='bottom', fontsize=9, color='#1f77b4')
for bar in bars_f:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, h + 2, f'{h:.0f}%',
                ha='center', va='bottom', fontsize=9, color='#d62728')

plt.tight_layout()
os.makedirs('/Users/vsokolov/Dropbox/papers/lp/fig', exist_ok=True)
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/knapsack_integer_mc2.pdf',
            bbox_inches='tight')
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/knapsack_integer_mc2.png',
            dpi=150, bbox_inches='tight')
print("\nFigure saved to fig/knapsack_integer_mc2.pdf")
