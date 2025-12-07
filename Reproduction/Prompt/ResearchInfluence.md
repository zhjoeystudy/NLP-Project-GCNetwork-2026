Here is the **LLM-Friendly Guideline** for the Research Influence (RI) extraction stage. You can provide this directly to your CURSOR agent or use it to guide the implementation.

-----

# Guideline: Research Influence (RI) Extraction

## 1\. Objective

Implement a Python script to calculate a composite **Research Influence (RI)** score for each author. This score will serve as a latent variable in our downstream Bayesian Collaboration Model, capturing "Scientific Impact" by combining three highly correlated metrics: **H-index**, **Total Papers**, and **Total Citations**.

## 2\. Input Data

  * **Source File:** `data/processed/author_features.json`
  * **Format:** Dictionary keyed by Canonical Author Name.
  * **Required Fields per Author:**
      * `h_index` (int)
      * `total_papers` (int)
      * `total_citations` (int)

## 3\. Mathematical Logic (PCA Strategy)

Since influence metrics span orders of magnitude (e.g., citations vs. h-index) and are collinear, we cannot use them raw. We will use **Principal Component Analysis (PCA)** to extract the dominant signal.

1.  **Log-Transformation:** Apply $x' = \ln(x + 1)$ to all three metrics to handle power-law distributions and zero values.
2.  **Standardization:** Apply Z-score normalization ($z = \frac{x' - \mu}{\sigma}$) to ensure all metrics contribute equally regardless of scale.
3.  **Dimensionality Reduction:** Compute the **First Principal Component (PC1)**. This scalar value captures the maximum variance (shared information) among the three metrics.
4.  **Sign Alignment:** PCA direction is arbitrary. Ensure the calculated RI positively correlates with `total_citations`. If correlation \< 0, flip the sign ($RI = -RI$).

## 4\. Implementation Specification

**Script Name:** `scripts/03_calculate_influence.py`

### Functional Requirements

1.  **Load Data:** Read `data/processed/author_features.json`.
2.  **Vectorize:** Convert the dictionary to a pandas DataFrame.
3.  **Pipeline:** Use `scikit-learn` (`StandardScaler`, `PCA`) to compute the score.
4.  **Enrich:** Add a new field `research_influence` (float) to each author object in the JSON.
5.  **Visualize:** Generate a scatter plot (`RI` vs. `Log(Citations)`) to validate the metric visually.
6.  **Save:**
      * Save updated data to `data/processed/author_features.json` (overwrite or create new).
      * Save plot to `data/results/figures/ri_validation.png`.

### Code Template

Below is the reference implementation for the agent.

```python
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# =================CONFIGURATION=================
INPUT_PATH = "data/processed/author_features.json"
OUTPUT_PATH = "data/processed/author_features.json" # Update in place
FIGURE_DIR = "data/results/figures"
# ===============================================

def calculate_influence():
    # 1. Load Data
    print(f"Loading features from {INPUT_PATH}...")
    if not os.path.exists(INPUT_PATH):
        print(f"Error: {INPUT_PATH} not found.")
        return

    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Convert to DataFrame for processing
    df = pd.DataFrame.from_dict(data, orient='index')
    
    # 2. Preprocessing
    # Select metrics
    metrics = ['total_citations', 'total_papers', 'h_index']
    X = df[metrics].astype(float)
    
    # Log Transform (handling zeros)
    X_log = np.log1p(X)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    
    # 3. PCA Extraction
    pca = PCA(n_components=1)
    ri_scores = pca.fit_transform(X_scaled)
    
    # 4. Sign Alignment
    # Check correlation with citations. If negative, flip the scores.
    # We want High Influence = High Positive Score.
    correlation = np.corrcoef(X['total_citations'], ri_scores.flatten())[0,1]
    if correlation < 0:
        print("Flipping PCA sign to align with citations.")
        ri_scores = -ri_scores
        
    df['research_influence'] = ri_scores.flatten()
    
    # 5. Validation Output
    explained_variance = pca.explained_variance_ratio_[0]
    print(f"\nPCA Complete.")
    print(f"Explained Variance (PC1): {explained_variance:.2%}")
    print("Component Loadings (Impact on Score):")
    for name, loading in zip(metrics, pca.components_[0]):
        print(f"  - {name}: {loading:.4f}")

    # 6. Save Updated JSON
    # Update original dictionary with new RI values
    for author_name, ri in df['research_influence'].items():
        data[author_name]['research_influence'] = float(ri)
        
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f"\n✓ Updated features saved to {OUTPUT_PATH}")

    # 7. Visualization
    os.makedirs(FIGURE_DIR, exist_ok=True)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='research_influence', y='total_citations', hue='cohort', s=100, alpha=0.7)
    plt.yscale('log')
    plt.title(f'Research Influence (RI) Validation\nExplained Variance: {explained_variance:.1%}')
    plt.xlabel('Calculated Research Influence (Standard Deviations)')
    plt.ylabel('Total Citations (Log Scale)')
    plt.grid(True, which="both", ls="--", alpha=0.2)
    
    save_path = os.path.join(FIGURE_DIR, 'ri_validation.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Validation plot saved to {save_path}")

if __name__ == "__main__":
    calculate_influence()
```

## 5\. Verification Steps

After running the script, verify:

1.  **High Variance Explained:** The PC1 should explain \>85% of the variance (since papers/citations/h-index are strongly correlated).
2.  **Positive Alignment:** Authors with high citations must have positive RI scores (e.g., \> 1.0).
3.  **Plot Check:** The scatter plot should show a strong linear trend between RI and Log(Citations).


