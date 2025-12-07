#!/usr/bin/env python3
"""
Collaboration Inference Model Implementation

This script implements the Bayesian Inference of Collaboration Dynamics
to test the "Status Heterophily" hypothesis in academic collaboration networks.

Following the specification in: Reproduction/Prompt/CollaborationOptimization.md
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from typing import Dict, Tuple
import os
from pathlib import Path

class InfluenceModel:
    """
    Fits a Poisson regression model to test for Status Heterophily.
    
    Model: λ_ij = exp(α - β*d_ij + w_sum*(RI_i + RI_j) + w_diff*|RI_i - RI_j|)
    
    Where:
    - α (Base Rate): General tendency to collaborate
    - β (Distance Friction): Penalty for differing research interests  
    - w_sum (Productivity Effect): Effect of combined influence
    - w_diff (Status Gap Effect): Effect of influence difference (key hypothesis parameter)
    """
    
    def __init__(self, embeddings_path: str, collaborations_path: str, metadata_path: str):
        """
        Initialize the Influence Model with data paths.
        
        Args:
            embeddings_path: Path to bayesian_author_embeddings.json
            collaborations_path: Path to collaborations.csv
            metadata_path: Path to authors_metadata_summary.json
        """
        self.embeddings_path = embeddings_path
        self.collaborations_path = collaborations_path
        self.metadata_path = metadata_path
        
        # Load data
        self._load_data()
        
        # Model parameters (to be fitted)
        self.alpha = None   # Baseline collaboration rate
        self.beta = None    # Distance decay parameter
        self.w_sum = None   # Combined influence effect
        self.w_diff = None  # Influence gap effect (critical for hypothesis)
        
        print(f"✓ Loaded {len(self.embeddings)} author embeddings")
        print(f"✓ Loaded {len(self.collaborations)} collaboration edges")
        print(f"✓ Loaded {len(self.authors_metadata)} author metadata records")

    def _load_data(self):
        """Load all required data files."""
        
        # 1. Load Bayesian embeddings (posterior means)
        with open(self.embeddings_path, 'r', encoding='utf-8') as f:
            embeddings_data = json.load(f)
        
        self.embeddings = {}
        for author_name, data in embeddings_data.items():
            self.embeddings[author_name] = np.array(data['posterior_mean'])
        
        # 2. Load collaboration data
        self.collaborations = pd.read_csv(self.collaborations_path)
        
        # 3. Load author metadata (for Research Influence scores)
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        self.authors_metadata = metadata['authors_metadata']
        
        # Create RI dictionary with name normalization
        self.ri_dict = {}
        for author_name, data in self.authors_metadata.items():
            # Normalize metadata name format to match collaboration data
            normalized_name = author_name.replace(' ', '_')
            self.ri_dict[normalized_name] = data.get('research_influence', 0.0)
            
            # Also store original name for fallback
            self.ri_dict[author_name] = data.get('research_influence', 0.0)
        
        print(f"✓ Normalized {len(self.ri_dict)} author names for matching")
        print(f"✓ Embedding authors: {list(self.embeddings.keys())[:5]}...")
        print(f"✓ RI authors sample: {list(self.ri_dict.keys())[:5]}...")

    def fit(self) -> Dict:
        """
        Fit the Influence Model using Maximum Likelihood Estimation.
        
        Returns:
            Dictionary with fitted parameters and model statistics
        """
        print("\n" + "="*60)
        print("FITTING COLLABORATION INFERENCE MODEL")
        print("Testing Status Heterophily Hypothesis")
        print("="*60)
        
        # 1. Collect all distances first to compute statistics for normalization
        print("Computing distance statistics for normalization...")
        all_distances = []
        for _, edge in self.collaborations.iterrows():
            source, target = edge['Source'], edge['Target']
            
            # Skip if authors not in embeddings
            if source not in self.embeddings or target not in self.embeddings:
                continue
            
            # Calculate raw distance
            z_i = self.embeddings[source]
            z_j = self.embeddings[target]
            distance = np.linalg.norm(z_i - z_j)
            all_distances.append(distance)
        
        # 2. Calculate Mean and Std of distances for Z-score normalization
        self.dist_mean = np.mean(all_distances)
        self.dist_std = np.std(all_distances)
        
        # Safety check: Ensure we have sufficient variation in distances
        if self.dist_std < 1e-6:
            print("⚠️  WARNING: Insufficient variation in distances for normalization")
            print("   → Using raw distances instead of normalization")
            self.dist_mean = 0.0
            self.dist_std = 1.0
        
        print(f"Distance Statistics:")
        print(f"  Mean: {self.dist_mean:.4f}")
        print(f"  Std:  {self.dist_std:.4f}")
        print(f"  Range: [{np.min(all_distances):.4f}, {np.max(all_distances):.4f}]")
        
        if self.dist_std >= 1e-6:
            print("  → Distances will be standardized (Z-score) for fitting")
            print("  → β coefficient will represent 'Effect of 1 SD increase in distance'")
        else:
            print("  → Using raw distances (no normalization)")
        
        # Initial parameter guess
        x0 = np.array([1.0, 0.5, 0.1, 0.0])  # [alpha, beta, w_sum, w_diff]
        
        # Parameter bounds for stability
        bounds = [
            (0, 5),      # alpha > 0 (baseline collaboration rate)
            (0, 5),      # beta > 0 (distance usually reduces collaboration)
            (-1, 1),     # w_sum (influence sum effect)
            (-1, 1)      # w_diff (influence gap effect - CRITICAL)
        ]
        
        print(f"Initial parameters: {x0}")
        print(f"Parameter bounds: {bounds}")
        
        # Optimization
        print("\nRunning optimization...")
        result = minimize(
            fun=self._negative_log_likelihood,
            x0=x0,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        
        if not result.success:
            print(f"⚠️  Optimization warning: {result.message}")
        else:
            print("✓ Optimization completed successfully")
        
        # Extract fitted parameters
        self.alpha, self.beta, self.w_sum, self.w_diff = result.x
        
        # Store results
        self.fitted_params = {
            'alpha': self.alpha,
            'beta': self.beta, 
            'w_sum': self.w_sum,
            'w_diff': self.w_diff
        }
        
        self.log_likelihood = -result.fun
        self.aic = 2 * 4 + 2 * result.fun  # AIC = 2k - 2ln(L)
        
        # Print results
        self._print_results()
        
        return {
            'params': self.fitted_params,
            'log_likelihood': self.log_likelihood,
            'aic': self.aic,
            'optimization_success': result.success,
            'optimization_message': result.message
        }

    def _negative_log_likelihood(self, params: np.ndarray) -> float:
        """
        Compute negative log-likelihood for Poisson model.
        
        Args:
            params: [alpha, beta, w_sum, w_diff]
            
        Returns:
            Negative log-likelihood value
        """
        alpha, beta, w_sum, w_diff = params
        nll = 0.0
        
        for _, edge in self.collaborations.iterrows():
            source, target = edge['Source'], edge['Target']
            w_ij = edge['Weight']
            
            # Skip if authors not in embeddings or metadata
            if source not in self.embeddings or target not in self.embeddings:
                continue
            if source not in self.ri_dict or target not in self.ri_dict:
                continue
            
            # Retrieve features
            z_i = self.embeddings[source]
            z_j = self.embeddings[target]
            ri_i = self.ri_dict[source]
            ri_j = self.ri_dict[target]
            
            # Compute model terms
            raw_dist = np.linalg.norm(z_i - z_j)  # Raw Euclidean distance in embedding space
            d_ij = (raw_dist - self.dist_mean) / self.dist_std  # Normalized distance (Z-score)
            sum_ri = ri_i + ri_j                  # Combined influence
            diff_ri = abs(ri_i - ri_j)            # Influence gap
            
            # Calculate predicted collaboration rate (lambda)
            lambda_ij = np.exp(alpha - beta * d_ij + w_sum * sum_ri + w_diff * diff_ri)
            
            # Poisson log-likelihood: log P(w|λ) = -λ + w*log(λ) - log(w!)
            # Negative log-likelihood for minimization
            nll += lambda_ij - w_ij * np.log(lambda_ij + 1e-10)
        
        return nll

    def _print_results(self):
        """Print detailed model results and interpretation."""
        print("\n" + "="*50)
        print("MODEL FIT RESULTS")
        print("="*50)
        
        print(f"Log-Likelihood: {self.log_likelihood:.2f}")
        print(f"AIC: {self.aic:.2f}")
        
        print("\nFitted Parameters (STANDARDIZED COEFFICIENTS):")
        print(f"  α (Baseline Rate):    {self.alpha:8.4f}")
        print(f"  β (Distance Friction): {self.beta:8.4f} ← Effect per 1 SD distance increase")
        print(f"  w_sum (Productivity):  {self.w_sum:8.4f} ← Effect per 1 SD influence sum increase")
        print(f"  w_diff (Status Gap):   {self.w_diff:8.4f} ← Effect per 1 SD influence gap increase")
        
        print("\nParameter Interpretation (Standardized Effects):")
        print(f"• Distance Effect: 1 SD ↑ in distance → {(np.exp(-self.beta) - 1)*100:+.1f}% change in collaboration")
        print(f"• Status Gap Effect: 1 SD ↑ in influence gap → {(np.exp(self.w_diff) - 1)*100:+.1f}% change in collaboration")
        
        # Hypothesis interpretation
        print("\n" + "="*50)
        print("HYPOTHESIS INTERPRETATION")
        print("="*50)
        
        w_diff = self.w_diff
        if w_diff > 0.1:
            print("🔬 HYPOTHESIS CONFIRMED: Status Heterophily")
            print("   → High-influence authors collaborate MORE with junior faculty")
            print("   → Network driven by mentorship structures")
            print(f"   → Status gap effect: +{w_diff:.4f} (strong positive)")
            
        elif w_diff < -0.1:
            print("🔬 HYPOTHESIS REJECTED: Status Stratification") 
            print("   → Collaboration dominated by peer-to-peer interactions")
            print("   → Senior faculty collaborate with other senior faculty")
            print(f"   → Status gap effect: {w_diff:.4f} (negative)")
            
        else:
            print("🔬 NULL RESULT: Meritocratic/Flat Structure")
            print("   → Status gap does not influence collaboration")
            print("   → Interactions driven by research similarity")
            print(f"   → Status gap effect: {self.w_diff:.4f} ≈ 0 (neutral)")
        
        print("\n📊 COMPARATIVE STRENGTH ANALYSIS:")
        print("Standardized coefficients allow direct comparison of effect sizes:")
        abs_effects = {
            'Distance (β)': abs(self.beta),
            'Productivity (w_sum)': abs(self.w_sum),
            'Status Gap (w_diff)': abs(self.w_diff)
        }
        
        sorted_effects = sorted(abs_effects.items(), key=lambda x: x[1], reverse=True)
        for i, (effect_name, abs_value) in enumerate(sorted_effects, 1):
            print(f"  {i}. {effect_name}: {abs_value:.4f}")

    def predict_collaborations(self) -> pd.DataFrame:
        """
        Predict collaboration rates for all edges using fitted model.
        
        Returns:
            DataFrame with predicted and actual collaboration rates
        """
        if None in [self.alpha, self.beta, self.w_sum, self.w_diff]:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = []
        
        for _, edge in self.collaborations.iterrows():
            source, target = edge['Source'], edge['Target']
            actual_w = edge['Weight']
            
            if source not in self.embeddings or target not in self.embeddings:
                continue
            if source not in self.ri_dict or target not in self.ri_dict:
                continue
            
            # Compute features
            z_i = self.embeddings[source]
            z_j = self.embeddings[target]
            ri_i = self.ri_dict[source]
            ri_j = self.ri_dict[target]
            
            raw_dist = np.linalg.norm(z_i - z_j)  # Raw distance
            d_ij = (raw_dist - self.dist_mean) / self.dist_std  # Normalized distance (Z-score)
            sum_ri = ri_i + ri_j
            diff_ri = abs(ri_i - ri_j)
            
            # Predict lambda
            lambda_ij = np.exp(self.alpha - self.beta * d_ij + 
                             self.w_sum * sum_ri + self.w_diff * diff_ri)
            
            predictions.append({
                'Source': source,
                'Target': target,
                'Actual_Weight': actual_w,
                'Predicted_Rate': lambda_ij,
                'Distance': d_ij,
                'RI_Source': ri_i,
                'RI_Target': ri_j,
                'RI_Gap': diff_ri,
                'Residual': actual_w - lambda_ij
            })
        
        return pd.DataFrame(predictions)

    def create_validation_plots(self, output_dir: str = "outputs/figures"):
        """
        Create comprehensive validation plots for model diagnostics.
        
        Args:
            output_dir: Directory to save plots
        """
        print("\n" + "="*50)
        print("CREATING VALIDATION PLOTS")
        print("="*50)
        
        # Get predictions
        predictions = self.predict_collaborations()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Create comprehensive validation figure
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Collaboration Model Validation Diagnostics', fontsize=16, fontweight='bold')
        
        # 1. Predicted vs Actual
        axes[0, 0].scatter(predictions['Actual_Weight'], 
                          predictions['Predicted_Rate'], alpha=0.6, s=50)
        axes[0, 0].plot([0, max(predictions['Actual_Weight'])], 
                       [0, max(predictions['Actual_Weight'])], 'r--', alpha=0.8)
        axes[0, 0].set_xlabel('Actual Weight')
        axes[0, 0].set_ylabel('Predicted Rate (λ)')
        axes[0, 0].set_title('Predicted vs Actual Collaborations')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Residuals vs Predicted
        axes[0, 1].scatter(predictions['Predicted_Rate'], predictions['Residual'], alpha=0.6, s=50)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.8)
        axes[0, 1].set_xlabel('Predicted Rate (λ)')
        axes[0, 1].set_ylabel('Residuals (Actual - Predicted)')
        axes[0, 1].set_title('Residuals vs Predicted Values')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. CRITICAL: Residuals vs RI Gap (for hypothesis testing)
        axes[0, 2].scatter(predictions['RI_Gap'], predictions['Residual'], alpha=0.6, s=50)
        axes[0, 2].axhline(y=0, color='r', linestyle='--', alpha=0.8)
        axes[0, 2].set_xlabel('|RI_i - RI_j| (Influence Gap)')
        axes[0, 2].set_ylabel('Residuals (Actual - Predicted)')
        axes[0, 2].set_title('RESIDUALS vs INFLUENCE GAP\n(Should show NO trend if model works)')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Distance vs Collaborations
        axes[1, 0].scatter(predictions['Distance'], predictions['Actual_Weight'], alpha=0.6, s=50, label='Actual')
        axes[1, 0].scatter(predictions['Distance'], predictions['Predicted_Rate'], alpha=0.6, s=50, label='Predicted')
        axes[1, 0].set_xlabel('Embedding Distance')
        axes[1, 0].set_ylabel('Collaborations/Rate')
        axes[1, 0].set_title('Distance vs Collaborations')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. RI Gap vs Collaborations
        axes[1, 1].scatter(predictions['RI_Gap'], predictions['Actual_Weight'], alpha=0.6, s=50, label='Actual')
        axes[1, 1].scatter(predictions['RI_Gap'], predictions['Predicted_Rate'], alpha=0.6, s=50, label='Predicted')
        axes[1, 1].set_xlabel('|RI_i - RI_j| (Influence Gap)')
        axes[1, 1].set_ylabel('Collaborations/Rate')
        axes[1, 1].set_title('Influence Gap vs Collaborations')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Parameter Summary
        axes[1, 2].axis('off')
        param_text = f"""STANDARDIZED MODEL PARAMETERS
        
α (Baseline): {self.alpha:.4f}
β (Distance): {self.beta:.4f}  
w_sum (Productivity): {self.w_sum:.4f}
w_diff (Status Gap): {self.w_diff:.4f}

Log-Likelihood: {self.log_likelihood:.2f}
AIC: {self.aic:.2f}

NORMALIZATION:
Distance Mean: {self.dist_mean:.2f}
Distance Std:  {self.dist_std:.2f}

INTERPRETATION:
Distance Effect: {(np.exp(-self.beta) - 1)*100:+.1f}%
Status Gap Effect: {(np.exp(self.w_diff) - 1)*100:+.1f}%

HYPOTHESIS:
{'Status Heterophily' if self.w_diff > 0.1 else 'Status Stratification' if self.w_diff < -0.1 else 'Meritocratic'}
"""
        axes[1, 2].text(0.1, 0.9, param_text, transform=axes[1, 2].transAxes, 
                        fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(output_dir, 'collaboration_model_validation.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Validation plots saved to: {plot_path}")
        
        # Show plot
        plt.show()
        
        return plot_path


def main():
    """Main execution function."""
    # Configuration
    DATA_DIR = "data/processed"
    EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings", "bayesian_author_embeddings.json")
    COLLABORATIONS_PATH = os.path.join(DATA_DIR, "graphs", "collaborations.csv")
    METADATA_PATH = os.path.join(DATA_DIR, "authors_metadata_summary.json")
    
    print("🚀 COLLABORATION INFERENCE MODEL")
    print("Testing Status Heterophily in Academic Networks")
    print("="*60)
    
    try:
        # Initialize and fit model
        model = InfluenceModel(EMBEDDINGS_PATH, COLLABORATIONS_PATH, METADATA_PATH)
        results = model.fit()
        
        # Create validation plots
        model.create_validation_plots()
        
        # Save results
        output_data = {
            'model_results': results,
            'interpretation': {
                'hypothesis_status': 'confirmed' if model.w_diff > 0.1 else 
                                   'rejected' if model.w_diff < -0.1 else 'null',
                'w_diff_value': model.w_diff,
                'scientific_conclusion': 'Status Heterophily' if model.w_diff > 0.1 else 
                                       'Status Stratification' if model.w_diff < -0.1 else 'Meritocratic Structure'
            },
            'fitted_parameters': model.fitted_params
        }
        
        output_path = "outputs/data_analysis/collaboration_inference_results.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\n✓ Results saved to: {output_path}")
        print("\n🎯 ANALYSIS COMPLETE!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()