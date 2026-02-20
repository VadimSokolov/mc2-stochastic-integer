# MC² Stochastic and Integer Programming

Code accompanying the paper:

> Nick Polson and Vadim Sokolov. "MC² Stochastic and Integer Programming."

## Files

| File | Description |
|------|-------------|
| `knapsack_mc2.py` | Pincus 2D LP: Boltzmann mean convergence and feasible-set sampling |
| `portfolio_mc2.py` | Bayesian portfolio optimization with MALA sampler |
| `farmer_comparison.py` | Farmer problem: MC² vs SAA comparison with hit-and-run sampling |
| `integer_knapsack_mc2.py` | 0-1 knapsack: Gibbs sampler with κ-annealing |
| `vadim-farmer.R` | Farmer problem: Gibbs sampler with slice variables (R) |
| `truncated_normal_gibbs.R` | Truncated multivariate normal Gibbs sampler (R) |

## Requirements

- Python 3.8+ with NumPy and Matplotlib
- R 4.0+ (for `.R` files)

## Reproducing figures

```bash
python knapsack_mc2.py          # Figure 1 (Pincus LP)
python portfolio_mc2.py         # Figure 2 (portfolio)
python farmer_comparison.py     # Figure 4 (MC² vs SAA)
python integer_knapsack_mc2.py  # Figure 5 (0-1 knapsack)
```

All data are synthetically generated within the scripts.
