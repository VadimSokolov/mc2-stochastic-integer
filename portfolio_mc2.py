"""
MC² Portfolio Optimization Experiment
======================================
G(ω,x) = K - exp(-γ(r(ω)'x + r_f)),  r ~ N(μ, Σ)
E[G(ω,x)] = K - exp(-γ(μ'x + r_f) + γ²x'Σx/2)
x* = Σ⁻¹μ / γ

MC² samples from π_J(x) ∝ E[G(ω,x)]^J via MALA.
As J → ∞, π_J concentrates on x* (Pincus, 1968).
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)

# ── Setup ──
n = 5
gamma = 1.0
r_f = 0.02
K = 1.5

mu = np.array([0.08, 0.06, 0.10, 0.04, 0.07])
rng = np.random.RandomState(123)
F = rng.randn(n, 3) * 0.05
Sigma = F @ F.T + np.diag(rng.uniform(0.01, 0.03, n))
Sigma_inv = np.linalg.inv(Sigma)
x_star = Sigma_inv @ mu / gamma

exp_h_star = np.exp(-gamma * (mu @ x_star + r_f) + gamma**2 * x_star @ Sigma @ x_star / 2)
EG_star = K - exp_h_star

print(f"x* = {np.round(x_star, 4)}")
print(f"E[G(x*)] = {EG_star:.4f}")


def expected_G(x):
    h = -gamma * (mu @ x + r_f) + gamma**2 * x @ Sigma @ x / 2
    return K - np.exp(h)


def log_pi_J(x, J):
    eg = expected_G(x)
    return J * np.log(eg) if eg > 0 else -np.inf


def grad_log_pi_J(x, J):
    h = -gamma * (mu @ x + r_f) + gamma**2 * x @ Sigma @ x / 2
    exp_h = np.exp(h)
    eg = K - exp_h
    if eg <= 0:
        return np.zeros(n)
    dh = -gamma * mu + gamma**2 * Sigma @ x
    return -J * exp_h * dh / eg


def mc2_mala(J, n_iter, seed=42):
    """MC² via MALA targeting π_J(x) ∝ E[G(ω,x)]^J."""
    np.random.seed(seed)
    # Step size from posterior curvature at x*
    avg_sigma = np.diag(Sigma).mean()
    post_std = np.sqrt(EG_star / (J * exp_h_star * gamma**2 * avg_sigma))
    eps = post_std * 0.8  # slightly below posterior std for good acceptance

    x = np.ones(n) * 0.5
    log_p = log_pi_J(x, J)
    g = grad_log_pi_J(x, J)

    x_trace = np.zeros((n_iter, n))
    n_accept = 0

    for t in range(n_iter):
        noise = np.random.randn(n)
        x_prop = x + eps**2 / 2 * g + eps * noise
        log_p_prop = log_pi_J(x_prop, J)
        g_prop = grad_log_pi_J(x_prop, J)

        fwd = -np.sum((x_prop - x - eps**2 / 2 * g)**2) / (2 * eps**2)
        rev = -np.sum((x - x_prop - eps**2 / 2 * g_prop)**2) / (2 * eps**2)

        if np.log(np.random.uniform()) < log_p_prop - log_p + rev - fwd:
            x = x_prop
            log_p = log_p_prop
            g = g_prop
            n_accept += 1

        x_trace[t] = x

    return x_trace, n_accept / n_iter


# ── Experiments ──
n_iter = 8000
burn_in = 2000
J_vals = [5, 10, 20]
results = {}

for J in J_vals:
    trace, acc = mc2_mala(J, n_iter, seed=100+J)
    results[J] = trace
    post = trace[burn_in:]
    x_mean = post.mean(axis=0)
    err = np.linalg.norm(x_mean - x_star)
    print(f"J={J:2d}: ||x_bar-x*||={err:.4f}, accept={acc:.2f}")

# ── Table ──
print("\n" + "="*80)
print(f"Portfolio MC² Results (n={n}, γ={gamma}, K={K})")
print("="*80)
print(f"{'Asset':<8} {'x*':<10}", end="")
for J in J_vals:
    print(f"  {'J='+str(J):<12} {'SE':<8}", end="")
print()
print("-"*80)
for k in range(n):
    print(f"x_{k+1:<5} {x_star[k]:<10.4f}", end="")
    for J in J_vals:
        post = results[J][burn_in:]
        m = post[:, k].mean()
        se = post[:, k].std() / np.sqrt(len(post))
        print(f"  {m:<12.4f} {se:<8.4f}", end="")
    print()

# ── Figure ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (a) Trace plots for J=20
ax = axes[0]
t = results[20]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
for k in range(n):
    ax.plot(t[:, k], alpha=0.5, lw=0.4, color=colors[k], label=f'$x_{k+1}$')
    ax.axhline(y=x_star[k], color=colors[k], ls='--', lw=1.5)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Portfolio weight', fontsize=12)
ax.set_title('(a) MC$^2$ trace plots ($J=20$)', fontsize=13)
ax.legend(fontsize=9, loc='upper right', ncol=2)

# (b) Convergence of running mean
ax = axes[1]
w = 100
for J in J_vals:
    tr = results[J]
    cm = np.cumsum(tr, axis=0) / np.arange(1, n_iter + 1)[:, None]
    mse = np.sum((cm - x_star)**2, axis=1)
    sm = np.convolve(np.log10(mse + 1e-20), np.ones(w)/w, mode='valid')
    ax.plot(range(w - 1, n_iter), sm, lw=1.5, label=f'$J={J}$')
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel(r'$\log_{10} \|\bar{x} - x^*\|^2$', fontsize=12)
ax.set_title(r'(b) Convergence of $\bar{x}$ to $x^*$', fontsize=13)
ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/portfolio_mc2.pdf', bbox_inches='tight')
plt.savefig('/Users/vsokolov/Dropbox/papers/lp/fig/portfolio_mc2.png', dpi=150, bbox_inches='tight')
print("\nFigure saved to fig/portfolio_mc2.pdf")
