"""
MC² Linear Programming Example (Pincus 1968)
=============================================
max c₁x₁ + c₂x₂  s.t.  x₁ + bx₂ ≤ t,  x₁ ≥ 0,  x₂ ≥ 0

Demonstrates the MC² approach on a 2D LP where Boltzmann expectations
can be computed in closed form (Pincus, Operations Research, 1968).

The Boltzmann distribution is  π_κ(x) ∝ exp(κ · F(x))  on the feasible
simplex.  As κ → ∞, the mean E_κ[x] → x*, the LP optimum.  We compare:
  (1) exact Boltzmann expectations (numerical quadrature),
  (2) MC² hit-and-run sampler estimates.

Hit-and-run: at each step pick a uniform random direction on S¹, find the
feasible chord, and sample from the truncated exponential along it.
This avoids the axis-aligned mixing failure of coordinate Gibbs.
"""

import math
import numpy as np
from scipy import integrate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)

# ── Problem data ──
c1, c2 = 2.0, 5.0      # objective coefficients
b_coef = 2.0            # constraint: x1 + b*x2 <= t
t_rhs  = 6.0            # right-hand side

# LP optimum: at (0, t/b) if c2/b > c1, else at (t, 0)
if c2 / b_coef > c1:
    x_star = np.array([0.0, t_rhs / b_coef])
else:
    x_star = np.array([t_rhs, 0.0])
f_star = c1 * x_star[0] + c2 * x_star[1]
print(f"LP optimum: x* = ({x_star[0]:.1f}, {x_star[1]:.1f}), "
      f"F* = {f_star:.1f}")


# ── Exact Boltzmann expectations via quadrature ──
def boltzmann_expectations(kappa, c1, c2, b, t):
    """Compute E_κ[x₁], E_κ[x₂] via numerical integration.

    Subtracts F* = max-objective from the exponent to avoid overflow.
    """
    f_max = max(c1 * t, c2 * t / b, 0.0)  # max of F at vertices

    def integrand_Z(x2, x1):
        return math.exp(kappa * (c1 * x1 + c2 * x2 - f_max))

    def integrand_x1(x2, x1):
        return x1 * math.exp(kappa * (c1 * x1 + c2 * x2 - f_max))

    def integrand_x2(x2, x1):
        return x2 * math.exp(kappa * (c1 * x1 + c2 * x2 - f_max))

    x2_upper = lambda x1: (t - x1) / b
    Z, _ = integrate.dblquad(integrand_Z, 0, t, 0, x2_upper)
    Ex1, _ = integrate.dblquad(integrand_x1, 0, t, 0, x2_upper)
    Ex2, _ = integrate.dblquad(integrand_x2, 0, t, 0, x2_upper)
    return Ex1 / Z, Ex2 / Z


# ── MC² hit-and-run sampler ──
def mc2_hitandrun_lp(kappa, n_sweeps, n_chains=5, seed=0):
    """
    MC² hit-and-run sampler for the 2D LP on the simplex
    {x₁ ≥ 0, x₂ ≥ 0, x₁ + b·x₂ ≤ t}.

    At each step: pick a random direction on S¹, find the feasible
    chord, and sample from the truncated exponential along it.
    """
    c_vec = np.array([c1, c2])
    all_x1, all_x2 = [], []

    for ch in range(n_chains):
        rng = np.random.RandomState(seed + ch * 137)
        x = np.array([t_rhs / 3.0, t_rhs / (3.0 * b_coef)])

        chain_x1 = np.empty(n_sweeps)
        chain_x2 = np.empty(n_sweeps)

        for s in range(n_sweeps):
            # Random direction on the unit circle
            d = rng.randn(2)
            d /= math.sqrt(d[0]**2 + d[1]**2)

            # Find α interval: x + α·d feasible
            alpha_lo = -1e30
            alpha_hi = 1e30

            for j in range(2):
                if d[j] > 1e-15:
                    alpha_lo = max(alpha_lo, -x[j] / d[j])
                elif d[j] < -1e-15:
                    alpha_hi = min(alpha_hi, -x[j] / d[j])

            # Capacity: (x₁+α d₁) + b(x₂+α d₂) ≤ t
            g = d[0] + b_coef * d[1]
            slack = t_rhs - x[0] - b_coef * x[1]
            if g > 1e-15:
                alpha_hi = min(alpha_hi, slack / g)
            elif g < -1e-15:
                alpha_lo = max(alpha_lo, slack / g)

            if alpha_lo >= alpha_hi - 1e-15:
                chain_x1[s], chain_x2[s] = x[0], x[1]
                continue

            # Sample α from exp(κ · c'·d · α) on [alpha_lo, alpha_hi]
            rate = kappa * float(c_vec @ d)
            alpha = _sample_trunc_exp_ab(rate, alpha_lo, alpha_hi, rng)
            x = x + alpha * d
            # Clip for numerical safety
            x[0] = max(x[0], 0.0)
            x[1] = max(x[1], 0.0)

            chain_x1[s] = x[0]
            chain_x2[s] = x[1]

        all_x1.append(chain_x1)
        all_x2.append(chain_x2)

    burn = n_sweeps // 5
    x1_pool = np.concatenate([ch[burn:] for ch in all_x1])
    x2_pool = np.concatenate([ch[burn:] for ch in all_x2])
    return x1_pool.mean(), x2_pool.mean(), all_x1, all_x2


def _sample_trunc_exp_ab(rate, a, b_val, rng):
    """Sample from density ∝ exp(rate·x) on [a, b_val]."""
    L = b_val - a
    if L <= 0:
        return a
    u = rng.uniform()
    rL = rate * L
    if abs(rL) < 1e-8:
        return a + u * L
    if rL > 500:
        return b_val + math.log(u) / rate
    if rL < -500:
        return a - math.log(u) / rate
    return a + math.log1p(u * math.expm1(rL)) / rate


# ── Run experiments ──
kappa_vals = np.array([0.5, 1, 2, 5, 10, 20, 50])
n_sweeps = 2000
n_chains = 5

print(f"\nComputing Boltzmann expectations (quadrature + MC²)...")
exact_x1 = np.zeros(len(kappa_vals))
exact_x2 = np.zeros(len(kappa_vals))
mc2_x1   = np.zeros(len(kappa_vals))
mc2_x2   = np.zeros(len(kappa_vals))

for ki, kappa in enumerate(kappa_vals):
    ex1, ex2 = boltzmann_expectations(kappa, c1, c2, b_coef, t_rhs)
    exact_x1[ki] = ex1
    exact_x2[ki] = ex2

    mx1, mx2, _, _ = mc2_hitandrun_lp(kappa, n_sweeps, n_chains, seed=100)
    mc2_x1[ki] = mx1
    mc2_x2[ki] = mx2

    print(f"  kappa={kappa:5.1f}:  exact=({ex1:.3f}, {ex2:.3f})  "
          f"MC2=({mx1:.3f}, {mx2:.3f})")

# Collect scatter samples at selected κ values for panel (b)
scatter_kappas = [1, 5, 20]
scatter_samples = {}
for kappa in scatter_kappas:
    _, _, ax1, ax2 = mc2_hitandrun_lp(kappa, n_sweeps, n_chains, seed=200)
    burn = n_sweeps // 5
    scatter_samples[kappa] = (
        np.concatenate([ch[burn:] for ch in ax1]),
        np.concatenate([ch[burn:] for ch in ax2]),
    )

# ── Figure (2-panel) ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (a) Boltzmann mean vs κ
ax = axes[0]
ax.plot(kappa_vals, exact_x1, 's-', color='#d62728', lw=1.5, ms=6,
        label=r'$E_\kappa[x_1]$ (exact)', zorder=3)
ax.plot(kappa_vals, mc2_x1, 's', mfc='none', mec='#d62728', ms=9,
        label=r'$E_\kappa[x_1]$ (MC$^2$)', zorder=4)
ax.plot(kappa_vals, exact_x2, 'o-', color='#1f77b4', lw=1.5, ms=6,
        label=r'$E_\kappa[x_2]$ (exact)', zorder=3)
ax.plot(kappa_vals, mc2_x2, 'o', mfc='none', mec='#1f77b4', ms=9,
        label=r'$E_\kappa[x_2]$ (MC$^2$)', zorder=4)
ax.axhline(y=x_star[0], color='#d62728', ls=':', lw=1, alpha=0.5)
ax.axhline(y=x_star[1], color='#1f77b4', ls=':', lw=1, alpha=0.5)
ax.set_xlabel(r'$\kappa$', fontsize=12)
ax.set_ylabel('Boltzmann mean', fontsize=12)
ax.set_title(r'(a) $E_\kappa[\mathbf{x}]$ convergence to LP optimum',
             fontsize=13)
ax.legend(fontsize=9, loc='center right')
ax.set_xscale('log')

# (b) Sample scatter on feasible simplex
ax = axes[1]
tri = plt.Polygon([(0, 0), (t_rhs, 0), (0, t_rhs / b_coef)],
                  fill=False, edgecolor='black', lw=1.5)
ax.add_patch(tri)
colors_scatter = {1: '#2ca02c', 5: '#ff7f0e', 20: '#9467bd'}
for kappa in scatter_kappas:
    sx, sy = scatter_samples[kappa]
    idx = np.random.choice(len(sx), min(400, len(sx)), replace=False)
    ax.scatter(sx[idx], sy[idx], s=8, alpha=0.35, color=colors_scatter[kappa],
               label=rf'$\kappa={kappa}$')
ax.plot(*x_star, '*', ms=18, color='black', zorder=5, label='LP optimum')
ax.set_xlabel('$x_1$', fontsize=12)
ax.set_ylabel('$x_2$', fontsize=12)
ax.set_title('(b) MC$^2$ samples on feasible simplex', fontsize=13)
ax.legend(fontsize=9, loc='upper right')
ax.set_xlim(-0.3, t_rhs + 0.3)
ax.set_ylim(-0.15, t_rhs / b_coef + 0.15)
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/knapsack_mc2.pdf',
            bbox_inches='tight')
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/knapsack_mc2.png',
            dpi=150, bbox_inches='tight')
print("\nFigure saved to fig/knapsack_mc2.pdf")
