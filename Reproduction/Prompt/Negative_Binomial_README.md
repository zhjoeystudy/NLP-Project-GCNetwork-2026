# Negative Binomial Model Implementation

This document describes the new Negative Binomial model implementation for collaboration inference, created as an alternative to the existing Poisson model for handling overdispersed count data.

## Overview

The Negative Binomial model addresses the fundamental limitation of the Poisson model in handling overdispersed and zero-inflated collaboration data. While the Poisson model assumes variance = mean, the Negative Binomial model adds a dispersion parameter (θ) that allows variance > mean, making it more suitable for real-world collaboration networks.

## Files Created

### 1. Model Implementation
- **`scripts/05_collaboration_inference_negative_binomial.py`**: Complete Negative Binomial model implementation
  - Same mathematical structure as Poisson model: `μ_ij = exp(α - β*d_ij + w_sum*(RI_i + RI_j) + w_diff*|RI_i - RI_j|)`
  - Enhanced likelihood function using Negative Binomial distribution
  - Dispersion parameter estimation
  - Comprehensive results and interpretation

### 2. Graph Sampling
- **`scripts/06_negative_binomial_graph_sampling.py`**: Synthetic graph generation using Negative Binomial model
  - Generates graphs by sampling from Negative Binomial distribution
  - Compares with Poisson sampling for direct model comparison
  - Produces validation plots and summary reports

### 3. Model Comparison
- **`scripts/07_model_comparison.py`**: Comprehensive comparison script
  - Runs both Poisson and Negative Binomial models
  - Compares AIC, log-likelihood, and parameter estimates
  - Generates comparison plots and detailed reports
  - Provides recommendations on which model to use

## Key Advantages of Negative Binomial Model

1. **Handles Overdispersion**: Unlike Poisson, can model data where variance > mean
2. **Better Zero-Inflation Handling**: More flexible for sparse networks
3. **Improved Graph Generation**: More realistic synthetic networks
4. **Statistical Validity**: More appropriate for real-world collaboration data

## Usage Instructions

### Option 1: Run Individual Models

```bash
# Run Negative Binomial model
python scripts/05_collaboration_inference_negative_binomial.py

# Run graph sampling with Negative Binomial
python scripts/06_negative_binomial_graph_sampling.py

# Run original Poisson model for comparison
python scripts/05_collaboration_inference_complete.py
```

### Option 2: Run Comprehensive Comparison

```bash
# This will run both models and provide detailed comparison
python scripts/07_model_comparison.py
```

## Model Parameters

The Negative Binomial model estimates 5 parameters:
- **α (alpha)**: Baseline collaboration rate
- **β (beta)**: Distance friction parameter
- **w_sum**: Combined influence effect
- **w_diff**: Status gap effect (critical for hypothesis testing)
- **θ (theta)**: Dispersion parameter (>0, handles overdispersion)

## Interpretation

The model maintains the same scientific interpretation as the Poisson version:

- **w_diff > 0.1**: Status Heterophily confirmed (high-influence authors collaborate more with junior faculty)
- **w_diff < -0.1**: Status Stratification (collaboration dominated by peer-to-peer interactions)
- **w_diff ≈ 0**: Meritocratic/Flat Structure (status gap doesn't influence collaboration)

## Output Files

### Model Results
- `outputs/data_analysis/collaboration_inference_negative_binomial_results.json`

### Graph Sampling Results
- `outputs/figures/negative_binomial_comparison/model_comparison.png`
- `outputs/figures/negative_binomial_comparison/model_comparison_report.md`

### Comparison Results
- `outputs/data_analysis/model_comparison_report.json`
- `outputs/figures/model_comparison/model_performance_comparison.png`

## When to Use Each Model

### Use Negative Binomial When:
- Data shows overdispersion (variance >> mean)
- Network has many zero collaborations
- You need more realistic synthetic graph generation
- Statistical rigor is paramount

### Use Poisson When:
- Data is well-described by Poisson assumptions
- You prefer simpler, more interpretable model
- Computational efficiency is critical
- Overdispersion is minimal (θ > 5)

## Technical Details

### Mathematical Formulation

The Negative Binomial likelihood for collaboration count w_ij is:

```
P(w_ij | μ_ij, θ) = Γ(w_ij + θ) / (Γ(w_ij + 1) * Γ(θ)) * (θ/(θ+μ_ij))^θ * (μ_ij/(θ+μ_ij))^w_ij
```

Where:
- μ_ij = exp(α - β*d_ij + w_sum*(RI_i + RI_j) + w_diff*|RI_i - RI_j|)
- θ = dispersion parameter (estimated from data)

### Parameter Estimation

- **Method**: Maximum Likelihood Estimation using scipy.optimize
- **Constraints**: θ > 0 (enforced via bounds)
- **Initialization**: θ₀ = 1.0 (weak prior)
- **Optimization**: L-BFGS-B with bounds

## Validation

The implementation includes comprehensive validation:
- ✅ Same mathematical structure as Poisson model for direct comparison
- ✅ Proper handling of zero collaborations
- ✅ Statistical significance testing for w_diff parameter
- ✅ Graph generation validation through posterior predictive checks
- ✅ Comprehensive model comparison framework

## Performance Expectations

Based on the analysis in `NegBin.md`, we expect:
- **Better AIC**: Negative Binomial should show lower AIC due to better fit
- **Improved Graph Generation**: More realistic edge density and clustering
- **Stable θ Estimates**: Dispersion parameter should be < 5, indicating significant overdispersion
- **Consistent w_diff**: Status gap effect should remain significant but potentially more accurate

This implementation provides a robust foundation for comparing Poisson and Negative Binomial approaches to collaboration inference, allowing you to make data-driven decisions about model selection for your specific research questions.