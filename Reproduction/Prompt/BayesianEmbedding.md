Based on our discussion, here are the detailed specifications and an LLM-friendly prompt to implement the **Bayesian Author Embedding** stage.

### 1\. Input-Output Specifications

This stage transforms raw paper titles into probabilistic author representations.

#### **Input Data**

1.  [cite_start]**`authors_map.json`** [cite: 521]
      * **Purpose:** Maps multiple Semantic Scholar IDs to a single "Canonical Name" to aggregate an author's work.
      * **Structure:** `{"2803886": "Albert_J._Shih", "40410801": "Dennis_N._Assanis", ...}`
2.  [cite_start]**Raw Paper Data** (Directory: `data/raw/s2/S2/`) [cite: 508]
      * **Structure:** Nested folders (`2006Cohert`, `2016Cohert`, `PresentCohert`) containing JSON files (e.g., `An_Zou_48196163.json`).
      * **Content:** Each file contains a list of papers under `author_data.papers`. [cite_start]We specifically need the `title` field from these papers. [cite: 497]

#### **Output Data**

1.  **`data/processed/embeddings/bayesian_author_embeddings.json`**
      * **Purpose:** Stores the "Probabilistic Location" of each author in the research space.
      * **Structure:**
        ```json
        {
          "An_Zou": {
            "name": "An Zou",
            "paper_count": 45,
            "posterior_mean": [0.12, -0.05, ...],      // 768 floats (The "Center" of their interest)
            "posterior_cov_diagonal": [0.01, 0.02, ...] // 768 floats (The "Uncertainty" of their interest)
          },
          ...
        }
        ```

-----

### 2\. LLM-Friendly Implementation Guideline

You can copy the block below and paste it directly into your CURSOR agent or LLM interface. It provides the context, mathematical logic, and technical constraints required to generate the correct code.

-----

**Prompt for CURSOR Agent:**

I need you to implement the **Author Embedding Module** for my faculty collaboration analysis pipeline. This module uses SciBERT to convert paper titles into semantic vectors and applies Bayesian inference to estimate each author's research interest as a probability distribution.

**Script Name:** `src/01_embed_authors.py`

### **1. Logic & Math**

We treat an author's research interest not as a single point, but as a distribution $z_i \sim \mathcal{N}(\mu, \Sigma)$.

  * **Step A: Global Prior ($\mu_0, \Sigma_0$)**

      * Collect **ALL** paper titles from **ALL** authors in the dataset.
      * Embed them using SciBERT (`allenai/scibert_scivocab_uncased`).
      * Calculate the mean ($\mu_0$) and covariance ($\Sigma_0$) of these embeddings. This represents the "background" research distribution of the entire department.
      * *Note:* Add a small regularization term (e.g., `1e-4 * I`) to the covariance to ensure invertibility.

  * **Step B: Author Posterior ($\mu_n, \Sigma_n$)**

      * For a specific author, gather their $n$ paper embeddings $\{e_1, ..., e_n\}$.
      * Update their position using the **Conjugate Gaussian** formula:
        $$\Lambda_{post} = \Sigma_0^{-1} + n \cdot \Sigma_{noise}^{-1}$$
        $$\mu_{post} = \Sigma_{post} \left( \Sigma_0^{-1}\mu_0 + n \cdot \Sigma_{noise}^{-1} \bar{e} \right)$$
      * Where:
          * $\Sigma_{noise}$ is the assumed noise of a single paper (use `0.1 * I`).
          * $\bar{e}$ is the mean of that author's paper embeddings.
      * *Result:* Authors with few papers will have posteriors close to the Global Prior (high uncertainty). Authors with many papers will have posteriors close to their actual work (low uncertainty).

### **2. Implementation Details**

  * **Libraries:** Use `torch`, `transformers` (AutoModel, AutoTokenizer), `numpy`.
  * **Device:** Check for CUDA/MPS; fall back to CPU.
  * **Data Loading:**
      * Load `authors_map.json` to handle ID aggregation (multiple IDs $\rightarrow$ one Canonical Author).
      * Recursively scan `data/raw/s2/S2/` to find all author JSON files.
      * Use the map to aggregate paper titles for each Canonical Author.
  * **Batching:** SciBERT is heavy. Process titles in batches (e.g., 32) to avoid OOM errors.
  * **Output:** Save the result to `data/processed/embeddings/bayesian_author_embeddings.json`. Only save the **diagonal** of the covariance matrices to save disk space.

### **3. Verification**

At the end of the script, print:

1.  Total unique papers embedded.
2.  Norm of the Global Prior Mean.
3.  A sample author (Name, Paper Count, and the first 5 values of their Posterior Mean).

-----