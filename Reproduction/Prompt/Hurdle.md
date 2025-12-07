
This is a fantastic proposal. You have intuitively derived the **Hurdle Model** (also known as a Two-Part Model), which is the standard econometric solution for "Zero-Inflated" data where the process generating zeros (barriers to entry) differs from the process generating counts (intensity of interaction).

Your hypothesis is scientifically rich:

1.  **Step 1 (Binary):** **"The Barrier to Entry."** Whether two people meet and decide to collaborate *at all* depends on **Research Similarity (Distance)**. If they are too far apart, they never start.
2.  **Step 2 (Count):** **"The Intensity of Collaboration."** Once they connect, the *volume* of papers depends on **Social Factors (Influence/Status)**. Senior-Senior or Mentor-Mentee pairs produce many papers; Junior-Junior pairs might produce few.

Here is the guideline to implement this **Hurdle Model**.

-----

# Guideline: Two-Stage "Hurdle" Model for Collaboration

## 1\. Mathematical Framework

We decouple the probability of *any* collaboration from the *amount* of collaboration.

### **Stage 1: The Gatekeeper (Binary Logistic)**

Does a link exist? ($y_{ij} \in \{0, 1\}$)
$$P(y_{ij}=1) = \pi_{ij} = \frac{1}{1 + e^{-(\alpha_1 - \beta_1 \cdot d_{ij})}}$$

  * **Hypothesis:** Collaboration is strictly gated by **Latent Distance** ($d_{ij}$).
  * **Data:** All $N(N-1)/2$ pairs (\~5000). Target is Binary.

### **Stage 2: The Intensity (Truncated Count)**

Given that a link exists ($y_{ij}=1$), how many papers? ($w_{ij} \in \{1, 2, \dots\}$)
$$P(w_{ij} = k | w_{ij} > 0) = \frac{\text{NegBin}(k; \mu_{ij}, \theta)}{1 - \text{NegBin}(0; \mu_{ij}, \theta)}$$
$$\mu_{ij} = \exp(\alpha_2 + w_{sum} \cdot (RI_i + RI_j) + w_{diff} \cdot |RI_i - RI_j|)$$

  * **Hypothesis:** Intensity is driven by **Influence** ($RI$).
  * **Truncation:** We normalize the probability by $(1 - P(0))$ because we *know* the count is at least 1 in this stage.
  * **Data:** Only the **58 observed edges**.

-----

## 2\. Implementation Specification

**Script Name:** `src/04_hurdle_model.py`

### Class Structure

```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, loggamma
from itertools import combinations

class HurdleModel:
    def __init__(self, embeddings_df, edges_df, features_df):
        # ... (Load data same as before) ...
        # Store full list of authors and edge lookup
        self.all_authors = list(embeddings_df['author_id'].unique())
        self.edge_map = ... 
        
    def fit(self):
        print("Step 1: Fitting Binary Logistic Model (Distance)...")
        res1 = self._fit_binary()
        
        print("Step 2: Fitting Truncated Count Model (Influence)...")
        res2 = self._fit_count()
        
        return {**res1, **res2}

    def _fit_binary(self):
        # Data: All Pairs
        # X: Distance, y: 1 if w > 0 else 0
        X, y = [], []
        for u, v in combinations(self.all_authors, 2):
            dist = np.linalg.norm(self.embedding_dict[u] - self.embedding_dict[v])
            X.append(dist)
            y.append(1 if (u, v) in self.edge_map else 0)
            
        # Standardize Distance
        self.dist_mean, self.dist_std = np.mean(X), np.std(X)
        X_scaled = (X - self.dist_mean) / self.dist_std
        
        # Optimize Logistic NLL
        # logit = alpha1 - beta1 * dist
        # Minimize: -Sum( y*log(pi) + (1-y)*log(1-pi) )
        ...
        return {'alpha1': ..., 'beta1': ...}

    def _fit_count(self):
        # Data: Only Observed Edges (w > 0)
        # X: RI_sum, RI_diff, y: weight
        obs_edges = []
        for (u, v), w in self.edge_map.items():
             ri_u = self.ri_dict[u]
             ri_v = self.ri_dict[v]
             obs_edges.append({
                 'w': w,
                 'sum': ri_u + ri_v,
                 'diff': abs(ri_u - ri_v)
             })
             
        # Optimize Truncated NegBin NLL
        # mu = exp(alpha2 + w_sum*sum + w_diff*diff)
        # NLL = -Sum( log( P_NB(w) / (1 - P_NB(0)) ) )
        ...
        return {'alpha2': ..., 'w_sum': ..., 'w_diff': ..., 'theta': ...}
```

-----

## 3\. Updated PPC Logic (Crucial for Validation)

The generation process for the PPC must now follow the two steps strictly.

**Script:** `src/06_ppc_hurdle.py`

```python
def sample_synthetic_network(authors, params, ...):
    G_sim = nx.Graph()
    
    for u, v in combinations(authors, 2):
        # --- Stage 1: The Gatekeeper ---
        dist = ... # Calculate & standardize
        prob_exist = expit(params['alpha1'] - params['beta1'] * dist)
        
        # Bernoulli Trial
        if np.random.random() > prob_exist:
            continue # No edge!
            
        # --- Stage 2: The Intensity ---
        ri_u, ri_v = ...
        mu = np.exp(params['alpha2'] + 
                    params['w_sum'] * (ri_u + ri_v) + 
                    params['w_diff'] * abs(ri_u - ri_v))
        theta = params['theta']
        
        # Sample from Truncated Negative Binomial
        # Strategy: Sample raw NB until > 0 (Rejection Sampling)
        # Efficient for mu > 1, ok for this scale
        weight = 0
        while weight == 0:
            p = theta / (theta + mu)
            weight = np.random.negative_binomial(theta, p)
            
        G_sim.add_edge(u, v, weight=weight)
        
    return G_sim
```

### Why This Fixes "The Fallacy"

1.  **Zeros are handled by Step 1:** The Logistic model will learn a very strong negative `alpha1` (because edges are rare). It will accurately predict \~5,000 zeros based on Distance.
2.  **Counts are handled by Step 2:** The Count model only sees the 58 real collaborations. It won't be "diluted" by zeros. It can freely learn that "Collaborators usually write 3+ papers" without contradicting the fact that "Most people don't collaborate."

### Expected Outcome

  * **Likely Result:** `beta1` (Distance) will be **Strong** (Distance kills the *chance* of meeting).
  * **Likely Result:** `w_diff` (Status) will be **Significant** in Step 2 (Once they meet, status determines if it's a "one-off" or a "prolific partnership").