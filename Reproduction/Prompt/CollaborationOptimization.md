Here is the **LLM-Friendly Guideline** for the Collaboration Inference Model. This document formalizes the mathematical framework, implementation details, and interpretation strategy for testing the "Status Heterophily" hypothesis (i.e., whether high-influence professors prioritize collaborating with junior faculty).

-----

# Guideline: Bayesian Inference of Collaboration Dynamics

## 1\. Objective

To infer the drivers of academic collaboration within the faculty network by comparing a **Baseline Latent Distance Model** against a **Status Heterophily Model**. Specifically, we aim to determine if collaboration is driven primarily by research similarity (Homophily) or if influence gaps (e.g., mentorship structures) play a significant role.

**Input Data Source:** `data/processed/authors_metadata_summary.json` (Contains pre-calculated `research_influence` scores).

-----

## 2\. Mathematical Framework

We model the number of co-authored papers $w_{ij}$ between author $i$ and author $j$ as a Poisson process driven by a rate parameter $\lambda_{ij}$.

### **A. Baseline Model (Homophily Only)**

Assumes collaboration is purely a function of how similar two authors are in the latent research space.

$$w_{ij} \sim \text{Poisson}(\lambda_{ij})$$
$$\lambda_{ij} = \exp(\alpha - \beta \cdot d_{ij})$$

  * **$d_{ij}$**: Euclidean distance between author embeddings (from SciBERT posterior means).
  * **$\alpha$ (Base Rate)**: General tendency of the faculty to collaborate.
  * **$\beta$ (Friction)**: The penalty for differing research interests. Higher $\beta$ implies distinct "silos."

### **B. Proposed Model (Status Heterophily)**

Extends the baseline to test if the **difference** in professional standing drives collaboration.

$$\lambda_{ij} = \exp(\alpha - \beta \cdot d_{ij} + w_{sum} \cdot (RI_i + RI_j) + \mathbf{w_{diff}} \cdot |RI_i - RI_j|)$$

  * **$RI$ (Research Influence)**: A composite score (derived via PCA from H-index, Citations, and Paper Count) representing an author's academic standing.
  * **$w_{sum}$ (Productivity Effect)**: Captures the general tendency of high-output authors to have more connections.
  * **$w_{diff}$ (The Hypothesis Tester)**: Captures the effect of the **influence gap** on collaboration likelihood.

-----

## 3\. Implementation Specification

### **Class Structure: `InfluenceModel`**

This Python class fits the 4-parameter model using Maximum Likelihood Estimation (MLE) via `scipy.optimize.minimize`.

**Key Code Snippet:**

```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict

class InfluenceModel:
    """
    Fits a Poisson regression model to test for Status Heterophily.
    Model: lambda_ij = exp(alpha - beta*d_ij + w_sum*(RI_i + RI_j) + w_diff*|RI_i - RI_j|)
    """
    def __init__(self, embeddings_df: pd.DataFrame, edges_df: pd.DataFrame, features_df: pd.DataFrame):
        self.embeddings_df = embeddings_df
        self.edges_df = edges_df
        
        # 1. Load Embeddings (Posterior Means)
        self.embedding_dict = {
            row['author_id']: row['posterior_mean']
            for _, row in embeddings_df.iterrows()
        }

        # 2. Load Research Influence (RI) Scores
        # Data source: data/processed/authors_metadata_summary.json
        self.ri_dict = {
            row['author_id']: row.get('research_influence', 0.0)
            for _, row in features_df.iterrows()
        }

        # Parameters to estimate
        self.alpha = None   # Baseline
        self.beta = None    # Distance decay
        self.w_sum = None   # General productivity
        self.w_diff = None  # Status gap effect

    def fit(self) -> Dict:
        print("\nFitting Influence Model (Testing High-Low Hypothesis)...")
        
        # Initial guess: [alpha, beta, w_sum, w_diff]
        x0 = np.array([1.0, 0.5, 0.1, 0.0])

        # Bounds for stability
        bounds = [
            (0, 5),      # alpha > 0
            (0, 5),      # beta > 0 (distance usually reduces collab)
            (-1, 1),     # w_sum
            (-1, 1)      # w_diff (Critical parameter)
        ]

        # Optimization
        result = minimize(
            fun=self._negative_log_likelihood,
            x0=x0,
            method='L-BFGS-B',
            bounds=bounds
        )

        self.alpha, self.beta, self.w_sum, self.w_diff = result.x
        
        return {
            'params': {'alpha': self.alpha, 'beta': self.beta, 'w_sum': self.w_sum, 'w_diff': self.w_diff},
            'log_likelihood': -result.fun,
            'aic': 2 * 4 + 2 * result.fun  # AIC = 2k - 2ln(L)
        }

    def _negative_log_likelihood(self, params: np.ndarray) -> float:
        alpha, beta, w_sum, w_diff = params
        nll = 0.0

        for _, edge in self.edges_df.iterrows():
            id_i, id_j = edge['author_i'], edge['author_j']
            
            # Retrieve Pre-computed Features
            z_i = self.embedding_dict[id_i]
            z_j = self.embedding_dict[id_j]
            ri_i = self.ri_dict.get(id_i, 0.0)
            ri_j = self.ri_dict.get(id_j, 0.0)

            # Compute Terms
            d_ij = np.linalg.norm(z_i - z_j)      # Latent Distance
            sum_ri = ri_i + ri_j                  # Cumulative Influence
            diff_ri = abs(ri_i - ri_j)            # Influence Gap

            # Calculate Rate (Lambda)
            lambda_ij = np.exp(alpha - beta * d_ij + w_sum * sum_ri + w_diff * diff_ri)

            # Poisson NLL contribution: -log(P(w|lambda)) ~ lambda - w*ln(lambda)
            w_ij = edge['weight']
            nll += lambda_ij - w_ij * np.log(lambda_ij + 1e-10)

        return nll
```

-----

## 4\. Interpretation Protocol

After running the model, analyze the sign and magnitude of **`w_diff`** to draw sociological conclusions about the faculty network.

| Outcome | Parameter Value | Scientific Interpretation |
| :--- | :--- | :--- |
| **Hypothesis Confirmed** | **$w_{diff} \gg 0$** (Positive) | **Hierarchical Mentorship.**<br>The network is driven by "High-Low" pairs. Star professors are likely collaborating with junior faculty or students, suggesting a strong mentorship culture or lab-based hierarchy where senior PIs supervise junior researchers. |
| **Hypothesis Rejected** | **$w_{diff} \ll 0$** (Negative) | **Status Stratification.**<br>Collaboration is dominated by "Peer-to-Peer" interactions. Senior faculty collaborate with other senior faculty, and juniors with juniors. This suggests a stratified network with potential barriers between career stages. |
| **Null Result** | **$w_{diff} \approx 0$** | **Meritocratic / Flat.**<br>The gap in status does not influence collaboration. Interactions are driven primarily by research interest overlap ($\beta$) and individual productivity ($w_{sum}$). |

### 5\. Validation Checklist

1.  **Check $\beta$:** It should remain positive. If $\beta$ becomes negative or zero, the embedding space may not be capturing semantic similarity correctly.
2.  **Compare AIC:** Compare the AIC of this model against the Baseline ($k=2$) model. A lower AIC indicates the "Influence Difference" term adds significant explanatory power.
3.  **Visual Check:** Plot the residuals ($w_{ij} - \lambda_{ij}$) against $|RI_i - RI_j|$. If the model is working, there should be no trend in the residuals.

# Updates 1 Dimension Normalization and interpretability
This is a sophisticated question that touches on **numerical stability** and **parameter interpretability**.

The short answer is: **No, they are not in the same numerical dimension, but the model will still fit correctly** because the regression coefficients ($\beta$ and $w$) act as scaling factors to bridge the gap.

However, you raised a valid concern. If the *scales* (magnitude of numbers) are drastically different, the optimizer might struggle, or the parameters might be hard to compare.

### 1\. Numerical Comparison

Let's look at the typical raw values coming into your model:

  * **Research Influence (RI):**

      * **Origin:** PCA on Z-scores.
      * **Scale:** Centered at 0, roughly **-3.0 to +3.0**.
      * **Unit:** "Standard Deviations of Impact."

  * **Latent Distance ($d_{ij}$):**

      * **Origin:** Euclidean distance between 768-dimensional SciBERT vectors.
      * **Scale:** Raw BERT embeddings usually have norms around $\sqrt{768} \approx 28$. Typical Euclidean distances between two vectors usually range from **5.0 to 15.0** (depending on similarity).
      * **Unit:** "Geometric Distance in Semantic Space."

### 2\. Will this cause a "Wrong Fit"?

**Mathematically, No.** The model equation is:
$$\ln(\lambda) = \dots - \beta \cdot d_{ij} + w \cdot RI \dots$$

The optimizer (BFGS) will simply learn a smaller $\beta$ to compensate for the larger $d_{ij}$.

  * If $d_{ij} \approx 10$ and we want a term impact of \~1.0, $\beta$ will settle around **0.1**.
  * If $RI \approx 2$ and we want a term impact of \~1.0, $w$ will settle around **0.5**.

Since the scales differ only by one order of magnitude ($10^1$ vs $10^0$), standard optimizers can handle this easily without numerical instability.

### 3\. The Better Approach: Standardization

While the fit won't be "wrong," it is scientifically better to **standardize the distance** as well.

**Why?**
If you standardize $d_{ij}$ (convert to Z-score), then $\beta$ and $w$ become **standardized coefficients**. You can then directly compare their magnitude to answer: *"Which matters more for collaboration: Research Similarity ($\beta$) or Status ($\gamma$)?"*

### 4\. Modified Code Recommendation

I recommend adding a simple normalization step inside `03_influence_model.py` just before fitting.

**Updated `fit` method logic:**

```python
    def fit(self) -> Dict:
        print("\nFitting Influence Model...")
        
        # 1. Collect all distances first to compute stats
        all_distances = []
        for _, edge in self.edges_df.iterrows():
            z_i = self.embedding_dict[edge['author_i']]
            z_j = self.embedding_dict[edge['author_j']]
            all_distances.append(np.linalg.norm(z_i - z_j))
            
        # 2. Calculate Mean and Std of distances
        self.dist_mean = np.mean(all_distances)
        self.dist_std = np.std(all_distances)
        
        print(f"Distance Stats: Mean={self.dist_mean:.2f}, Std={self.dist_std:.2f}")
        print("  -> Distances will be standardized (Z-score) for fitting.")

        # ... (Rest of optimization setup) ...
```

**Updated `_negative_log_likelihood` logic:**

```python
    def _negative_log_likelihood(self, params):
        alpha, beta, w_sum, w_diff = params
        
        # ... inside loop ...
        
        raw_dist = np.linalg.norm(z_i - z_j)
        # NORMALIZE DISTANCE HERE
        d_ij = (raw_dist - self.dist_mean) / self.dist_std
        
        # Now beta represents "Effect of 1 Standard Deviation increase in distance"
        # Just like w_sum represents "Effect of 1 SD increase in Influence"
        lambda_ij = np.exp(alpha - beta * d_ij + ...) 
```

**Outcome:**
This modification ensures both inputs are unit-less Z-scores (\~ -3 to +3).

  * If $\beta = 0.5$, increasing distance by 1 SD reduces collaboration by $e^{-0.5} \approx 60\%$.
  * If $w_{diff} = 0.2$, increasing influence gap by 1 SD increases collaboration by $e^{0.2} \approx 22\%$.

This makes your final report much more powerful because you can directly compare the "strength" of the two forces.