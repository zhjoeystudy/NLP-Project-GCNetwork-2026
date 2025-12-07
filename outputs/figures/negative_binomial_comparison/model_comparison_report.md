# Negative Binomial vs Poisson Model Comparison Report

## Model Parameters

### Negative Binomial Model
- alpha: -6.1983
- beta: 3.1879
- w_sum: -0.0951
- w_diff: -0.1349
- theta: 0.0268

### Poisson Model (from previous analysis)
- Parameters available in separate file

## Real Graph Metrics

- edges: 58.0000
- density: 0.0110
- avg_clustering: 0.1113
- avg_path_length: inf
- transitivity: 0.2819
- assortativity: -0.1469
- avg_degree: 1.1262

## Negative Binomial Synthetic Graphs

- edges: 67.6600 ± 8.2453
- density: 0.0131 ± 0.0016
- avg_clustering: 0.0123 ± 0.0128
- transitivity: 0.0321 ± 0.0301
- assortativity: -0.0025 ± 0.1114
- avg_degree: 1.3267 ± 0.1617

## Poisson Synthetic Graphs

- edges: 255.7600 ± 12.4202
- density: 0.0497 ± 0.0024
- avg_clustering: 0.2061 ± 0.0265
- transitivity: 0.2897 ± 0.0189
- assortativity: 0.2487 ± 0.0516
- avg_degree: 5.0149 ± 0.2435

## Model Comparison Summary

| Metric | Real | Negative Binomial | Poisson | Better Fit |
|--------|------|-------------------|---------|------------|
| edges | 58.0000 | 67.6600 ± 8.2453 | 255.7600 ± 12.4202 | Negative Binomial |
| density | 0.0110 | 0.0131 ± 0.0016 | 0.0497 ± 0.0024 | Negative Binomial |
| avg_clustering | 0.1113 | 0.0123 ± 0.0128 | 0.2061 ± 0.0265 | Poisson |
| transitivity | 0.2819 | 0.0321 ± 0.0301 | 0.2897 ± 0.0189 | Poisson |
| assortativity | -0.1469 | -0.0025 ± 0.1114 | 0.2487 ± 0.0516 | Negative Binomial |
| avg_degree | 1.1262 | 1.3267 ± 0.1617 | 5.0149 ± 0.2435 | Negative Binomial |
