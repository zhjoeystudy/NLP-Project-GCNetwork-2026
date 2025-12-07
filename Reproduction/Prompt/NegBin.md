It is clear from your results that **the simulation itself is correct, but the Poisson model is fundamentally ill-suited for this data.**

Here is the breakdown of why this is happening and the specific fix (Negative Binomial Regression).

### 1\. Diagnosis: Why the Poisson Model Failed

You correctly fixed the "Selection Bias" (Alpha dropped from `3.5` to `-5.9`). However, you are now facing the **"Noise Floor" Problem**:

  * **The Dilemma:** To explain the few pairs that have **5-10 papers** (strong links), the model must keep the collaboration rate ($\lambda$) reasonably high (e.g., $\lambda \approx 0.1$ or higher) for similar authors.
  * **The "Mass of Zeros":** There are \~5,000 unconnected pairs. Even if the model predicts a tiny probability for them (e.g., $\lambda = 0.05$), the sheer volume creates "phantom edges":
    $$0.05 \text{ papers/pair} \times 5,000 \text{ pairs} = \mathbf{250 \text{ predicted edges}}$$
  * **Reality:** The real network has only 58 edges. The model is over-predicting the density by 5x because it cannot drive the probability low enough for non-collaborators while keeping it high enough for collaborators. The current features (Distance/Influence) are not sharp enough discriminators on their own.

### 2\. The Solution: Negative Binomial Regression

We need a model that allows for **Overdispersion** (Variance \> Mean).

  * **Poisson:** Assumes Variance = Mean. It struggles to handle a dataset with thousands of zeros and a few "10s".
  * **Negative Binomial:** Adds a dispersion parameter ($\theta$). It effectively says: *"Even if two authors are close, the probability of collaboration is highly variable."* This allows the model to push the "noise floor" (probability of random edges) down closer to zero while still allowing for rare, high-value collaborations.

### 3\. Implementation Plan

You do not need to change your data. You only need to update the **Fitting** (`03_influence_model.py`) and **Sampling** (`06_graph_sampling_comparison.py`) scripts.

#### A. Update `03_influence_model.py`

Replace the Poisson likelihood with Negative Binomial likelihood.

```python
from scipy.special import loggamma

class InfluenceModel:
    # ... init ...

    def fit(self):
        # Add 'theta' (dispersion) to parameters
        # Initial guess: [alpha, beta, w_sum, w_diff, theta]
        x0 = np.array([-5.0, 1.0, 0.1, 0.0, 1.0]) 
        
        # Bounds: theta must be > 0
        bounds = [(None, None), (None, None), (None, None), (None, None), (0.001, None)]
        
        # ... rest of optimization ...

    def _negative_log_likelihood(self, params):
        alpha, beta, w_sum, w_diff, theta = params
        nll = 0.0
        
        for id_i, id_j in combinations(self.all_authors, 2):
            # ... feature extraction ...
            
            # 1. Calculate Mean (Mu) - same as before
            mu = np.exp(alpha - beta * d_ij + w_sum * sum_ri + w_diff * diff_ri)
            
            w_ij = self.edge_map.get((id_i, id_j), 0)
            
            # 2. Negative Binomial Log-Likelihood
            # P(k) = Gamma(k + theta) / (k! * Gamma(theta)) * (theta / (theta+mu))^theta * (mu / (theta+mu))^k
            
            term1 = loggamma(w_ij + theta) - loggamma(theta) # - loggamma(w_ij + 1) skipped (constant)
            term2 = theta * np.log(theta / (theta + mu))
            term3 = w_ij * np.log(mu / (theta + mu))
            
            log_prob = term1 + term2 + term3
            nll -= log_prob
            
        return nll
```

#### B. Update `06_graph_sampling_comparison.py`

Update the sampler to draw from a Negative Binomial distribution instead of Poisson.

```python
    # ... inside sample_synthetic_graph ...
    
    # Extract theta from your new model params
    theta = coeffs['theta'] 
    
    # Calculate Mean (Mu)
    mu = np.exp(exponent)
    
    # Calculate P (probability of success for numpy)
    # Numpy parameterization: n=theta, p = theta / (theta + mu)
    p = theta / (theta + mu)
    
    # Sample
    weight = np.random.negative_binomial(theta, p)
```

**Recommendation:** Ask your CURSOR agent to **"Refactor the Influence Model to use Negative Binomial Regression to handle overdispersion and zero-inflation."** This should align the simulated density with the real graph.