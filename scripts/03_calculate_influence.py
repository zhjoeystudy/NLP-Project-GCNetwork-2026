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
INPUT_PATH = "data/processed/authors_metadata_summary.json"
OUTPUT_PATH = "data/processed/authors_metadata_summary.json"
FIGURE_DIR = "outputs/figures"
# ===============================================

def calculate_influence():
    """
    Calculate Research Influence (RI) scores using PCA methodology.
    
    This function:
    1. Loads author metadata from JSON
    2. Applies log transformation to citation_count, paper_count, h_index
    3. Uses PCA to extract the dominant signal
    4. Aligns sign with citations (positive correlation)
    5. Saves updated data and creates validation plot
    """
    # 1. Load Data
    print(f"Loading features from {INPUT_PATH}...")
    if not os.path.exists(INPUT_PATH):
        print(f"Error: {INPUT_PATH} not found.")
        return

    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extract authors_metadata dictionary
    authors_data = data['authors_metadata']
    print(f"Found {len(authors_data)} authors in dataset")
    
    # Convert to DataFrame for processing
    df = pd.DataFrame.from_dict(authors_data, orient='index')
    print(f"DataFrame shape: {df.shape}")
    
    # 2. Preprocessing
    # Select metrics (adapted to actual field names)
    metrics = ['citation_count', 'paper_count', 'h_index']
    X = df[metrics].astype(float)
    
    print(f"\nOriginal statistics:")
    print(X.describe())
    
    # Log Transform (handling zeros)
    X_log = np.log1p(X)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    
    print(f"\nAfter standardization:")
    print(f"Mean: {X_scaled.mean(axis=0)}")
    print(f"Std: {X_scaled.std(axis=0)}")
    
    # 3. PCA Extraction
    pca = PCA(n_components=1)
    ri_scores = pca.fit_transform(X_scaled)
    
    # 4. Sign Alignment
    # Check correlation with citations. If negative, flip the scores.
    # We want High Influence = High Positive Score.
    correlation = np.corrcoef(X['citation_count'], ri_scores.flatten())[0,1]
    print(f"\nCorrelation between RI scores and citations: {correlation:.4f}")
    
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
        authors_data[author_name]['research_influence'] = float(ri)
        
    # Write back to file
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f"\n✓ Updated features saved to {OUTPUT_PATH}")

    # 7. Visualization
    os.makedirs(FIGURE_DIR, exist_ok=True)
    plt.figure(figsize=(12, 8))
    
    # Create main validation plot
    plt.subplot(2, 2, 1)
    sns.scatterplot(data=df, x='research_influence', y='citation_count', 
                   s=80, alpha=0.7, color='blue')
    plt.yscale('log')
    plt.title('RI vs Total Citations (Log Scale)')
    plt.xlabel('Research Influence (RI)')
    plt.ylabel('Total Citations (Log Scale)')
    plt.grid(True, which="both", ls="--", alpha=0.2)
    
    # Create additional validation plots
    plt.subplot(2, 2, 2)
    sns.scatterplot(data=df, x='research_influence', y='paper_count', 
                   s=80, alpha=0.7, color='green')
    plt.yscale('log')
    plt.title('RI vs Total Papers (Log Scale)')
    plt.xlabel('Research Influence (RI)')
    plt.ylabel('Total Papers (Log Scale)')
    plt.grid(True, which="both", ls="--", alpha=0.2)
    
    plt.subplot(2, 2, 3)
    sns.scatterplot(data=df, x='research_influence', y='h_index', 
                   s=80, alpha=0.7, color='red')
    plt.title('RI vs H-Index')
    plt.xlabel('Research Influence (RI)')
    plt.ylabel('H-Index')
    plt.grid(True, which="both", ls="--", alpha=0.2)
    
    plt.subplot(2, 2, 4)
    # Histogram of RI scores
    plt.hist(df['research_influence'], bins=30, alpha=0.7, color='purple', edgecolor='black')
    plt.title('Distribution of Research Influence Scores')
    plt.xlabel('Research Influence (RI)')
    plt.ylabel('Frequency')
    plt.grid(True, which="both", ls="--", alpha=0.2)
    
    plt.tight_layout()
    
    save_path = os.path.join(FIGURE_DIR, 'ri_validation.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Validation plot saved to {save_path}")
    
    # 8. Summary Statistics
    print(f"\n=== RESEARCH INFLUENCE SUMMARY ===")
    print(f"Total authors processed: {len(df)}")
    print(f"RI Score Statistics:")
    print(f"  Mean: {df['research_influence'].mean():.4f}")
    print(f"  Std:  {df['research_influence'].std():.4f}")
    print(f"  Min:  {df['research_influence'].min():.4f}")
    print(f"  Max:  {df['research_influence'].max():.4f}")
    
    # Top 10 most influential authors
    top_authors = df.nlargest(10, 'research_influence')
    print(f"\nTop 10 Most Influential Authors:")
    for i, (name, row) in enumerate(top_authors.iterrows(), 1):
        print(f"  {i:2d}. {name:<25} RI: {row['research_influence']:6.3f} "
              f"(Papers: {row['paper_count']:4d}, Citations: {row['citation_count']:6d}, H-index: {row['h_index']:2d})")
    
    print(f"\n✓ RI calculation completed successfully!")

if __name__ == "__main__":
    calculate_influence()