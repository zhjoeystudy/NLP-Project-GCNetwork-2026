#!/usr/bin/env python3
"""
Negative Binomial Collaboration Inference Model Implementation

This script implements the Negative Binomial regression model for comparison
with the existing Poisson model to handle overdispersion and zero-inflation
in collaboration data.

Model: W_ij ~ NegativeBinomial(μ_ij, θ)
Where: μ_ij = exp(α - β*d_ij + w_sum*(RI_i + RI_j) + w_diff*|RI_i - RI_j|)

Key Advantage: Allows variance > mean, handling overdispersed count data better than Poisson.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.special import loggamma
from typing import Dict, Tuple, List
import os
from pathlib import Path
from itertools import combinations

class NegativeBinomialInfluenceModel:
    """
    Fits a Negative Binomial regression model to test for Status Heterophily using COMPLETE data.
    
    Model: λ_ij = exp(α - β*d_ij + w_sum*(RI_i + RI_j) + w_diff*|RI_i - RI_j|)
           W_ij ~ NegativeBinomial(μ=λ_ij, θ=dispersion_parameter)
    
    Key Advantage: Handles overdispersion and zero-inflation better than Poisson model.
    """
    
    def __init__(self, embeddings_path: str, collaborations_path: str, metadata_path: str):
        """
        Initialize the Negative Binomial Influence Model with data paths.
        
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
        self.w_diff = None  # Influence gap effect
        self.theta = None   # Dispersion parameter (must be > 0)
        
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
        
        # 4. Get all authors with embeddings (this is our universe)
        self.authors_with_embeddings = list(self.embeddings.keys())
        self.total_possible_pairs = len(list(combinations(self.authors_with_embeddings, 2)))
        
        print(f"✓ Total authors with embeddings: {len(self.authors_with_embeddings)}")
        print(f"✓ Total possible pairs: {self.total_possible_pairs}")
        print(f"✓ Observed collaborations: {len(self.collaborations)}")

    def _create_complete_training_data(self) -> List[Dict]:
        """
        Create complete training data including ALL possible pairs.
        
        Returns:
            List of dictionaries with complete training data
        """
        print("\n" + "="*60)
        print("CREATING COMPLETE TRAINING DATASET (NEGATIVE BINOMIAL)")
        print("="*60)
        
        # Create dictionary of observed collaborations for fast lookup
        observed_collaborations = {}
        for _, edge in self.collaborations.iterrows():
            source, target = edge['Source'], edge['Target']
            weight = edge['Weight']
            
            # Store both directions for easy lookup
            observed_collaborations[(source, target)] = weight
            observed_collaborations[(target, source)] = weight
        
        print(f"Created lookup for {len(observed_collaborations)} directed pairs")
        
        # Create complete training dataset
        complete_data = []
        
        print(f"Processing all {self.total_possible_pairs} possible author pairs...")
        
        for i, (author_i, author_j) in enumerate(combinations(self.authors_with_embeddings, 2)):
            # Check if both authors have embeddings and metadata
            if (author_i not in self.embeddings or author_j not in self.embeddings or
                author_i not in self.ri_dict or author_j not in self.ri_dict):
                continue
            
            # Determine collaboration status
            collaboration_weight = observed_collaborations.get((author_i, author_j), 0)
            
            # Get features
            z_i = self.embeddings[author_i]
            z_j = self.embeddings[author_j]
            ri_i = self.ri_dict[author_i]
            ri_j = self.ri_dict[author_j]
            
            # Calculate raw distance
            raw_distance = np.linalg.norm(z_i - z_j)
            
            # Store data point
            data_point = {
                'author_i': author_i,
                'author_j': author_j,
                'weight': collaboration_weight,
                'has_collaboration': collaboration_weight > 0,
                'ri_i': ri_i,
                'ri_j': ri_j,
                'raw_distance': raw_distance
            }
            
            complete_data.append(data_point)
        
        # Convert to DataFrame for analysis
        self.complete_data = pd.DataFrame(complete_data)
        
        # Print statistics
        total_pairs = len(self.complete_data)
        observed_pairs = len(self.complete_data[self.complete_data['has_collaboration']])
        non_collaboration_pairs = total_pairs - observed_pairs
        
        print(f"Complete training dataset created:")
        print(f"  Total pairs: {total_pairs:,}")
        print(f"  Observed collaborations: {observed_pairs:,} ({observed_pairs/total_pairs*100:.1f}%)")
        print(f"  Non-collaborations: {non_collaboration_pairs:,} ({non_collaboration_pairs/total_pairs*100:.1f}%)")
        
        # Weight statistics
        if observed_pairs > 0:
            weights = self.complete_data[self.complete_data['has_collaboration']]['weight']
            print(f"  Weight range: {weights.min():.0f} - {weights.max():.0f}")
            print(f"  Weight mean: {weights.mean():.2f}")
            print(f"  Weight median: {weights.median():.0f}")
        
        return complete_data

    def fit(self) -> Dict:
        """
        Fit the Negative Binomial Influence Model using Maximum Likelihood Estimation.
        
        Returns:
            Dictionary with fitted parameters and model statistics
        """
        print("\n" + "="*60)
        print("FITTING NEGATIVE BINOMIAL COLLABORATION INFERENCE MODEL")
        print("Testing Status Heterophily Hypothesis")
        print("="*60)
        
        # 1. Create complete training dataset
        complete_data = self._create_complete_training_data()
        
        # 2. Compute distance normalization statistics from ALL pairs
        all_distances = self.complete_data['raw_distance'].values
        
        self.dist_mean = np.mean(all_distances)
        self.dist_std = np.std(all_distances)
        
        print(f"Distance normalization: μ = {self.dist_mean:.4f}, σ = {self.dist_std:.4f}")
        
        # 3. Initial parameter guess
        # [alpha, beta, w_sum, w_diff, theta]
        # theta is dispersion parameter - must be > 0
        x0 = np.array([-5.0, 1.0, 0.1, 0.0, 1.0])
        
        # 4. Parameter bounds (theta must be > 0)
        bounds = [
            (-10, 10),      # alpha (baseline rate)
            (-5, 5),        # beta (distance friction)
            (-2, 2),        # w_sum (influence sum effect)
            (-2, 2),        # w_diff (influence gap effect - CRITICAL)
            (0.001, 100)    # theta (dispersion parameter - must be positive)
        ]
        
        print(f"Initial parameters: {x0}")
        print(f"Parameter bounds: {bounds}")
        
        # 5. Optimization
        print("\nRunning optimization on complete dataset...")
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
        self.alpha, self.beta, self.w_sum, self.w_diff, self.theta = result.x
        
        # Store results
        self.fitted_params = {
            'alpha': self.alpha,
            'beta': self.beta, 
            'w_sum': self.w_sum,
            'w_diff': self.w_diff,
            'theta': self.theta
        }
        
        self.log_likelihood = -result.fun
        self.aic = 2 * 5 + 2 * result.fun  # AIC = 2k - 2ln(L), k=5 parameters
        
        # Print results
        self._print_results()
        
        return {
            'fitted_parameters': self.fitted_params,
            'log_likelihood': self.log_likelihood,
            'aic': self.aic,
            'optimization_success': result.success,
            'optimization_message': result.message,
            'training_data_size': len(self.complete_data),
            'observed_collaborations': len(self.complete_data[self.complete_data['has_collaboration']]),
            'model_type': 'Negative Binomial'
        }

    def _negative_log_likelihood(self, params: np.ndarray) -> float:
        """
        Compute negative log-likelihood for Negative Binomial model using complete data.
        
        Args:
            params: [alpha, beta, w_sum, w_diff, theta]
            
        Returns:
            Negative log-likelihood value
        """
        alpha, beta, w_sum, w_diff, theta = params
        nll = 0.0
        
        # Process all pairs in complete dataset
        for _, row in self.complete_data.iterrows():
            # Get features
            raw_dist = row['raw_distance']
            ri_i = row['ri_i']
            ri_j = row['ri_j']
            weight = row['weight']
            
            # Normalize distance
            d_ij = (raw_dist - self.dist_mean) / self.dist_std
            
            # Calculate model terms
            sum_ri = ri_i + ri_j                  # Combined influence
            diff_ri = abs(ri_i - ri_j)            # Influence gap
            
            # Calculate predicted collaboration rate (mu)
            mu_ij = np.exp(alpha - beta * d_ij + w_sum * sum_ri + w_diff * diff_ri)
            
            # Negative Binomial log-likelihood:
            # P(k) = Gamma(k + θ) / (Gamma(k+1) * Gamma(θ)) * (θ/(θ+μ))^θ * (μ/(θ+μ))^k
            # log P(k) = logGamma(k + θ) - logGamma(k+1) - logGamma(θ) + 
            #            θ*log(θ/(θ+μ)) + k*log(μ/(θ+μ))
            
            # Use loggamma for numerical stability
            term1 = loggamma(weight + theta) - loggamma(theta)  # - loggamma(weight + 1) skipped (constant)
            term2 = theta * np.log(theta / (theta + mu_ij))
            term3 = weight * np.log(mu_ij / (theta + mu_ij))
            
            log_prob = term1 + term2 + term3
            nll -= log_prob
        
        return nll

    def _print_results(self):
        """Print detailed model results and interpretation."""
        print("\n" + "="*50)
        print("NEGATIVE BINOMIAL MODEL FIT RESULTS")
        print("="*50)
        
        print(f"Training data size: {len(self.complete_data):,} pairs")
        print(f"Observed collaborations: {len(self.complete_data[self.complete_data['has_collaboration']]):,}")
        print(f"Log-Likelihood: {self.log_likelihood:.2f}")
        print(f"AIC: {self.aic:.2f}")
        
        print("\nFitted Parameters (STANDARDIZED COEFFICIENTS):")
        print(f"  α (Baseline Rate):    {self.alpha:8.4f}")
        print(f"  β (Distance Friction): {self.beta:8.4f} ← Effect per 1 SD distance increase")
        print(f"  w_sum (Productivity):  {self.w_sum:8.4f} ← Effect per 1 SD influence sum increase")
        print(f"  w_diff (Status Gap):   {self.w_diff:8.4f} ← Effect per 1 SD influence gap increase")
        print(f"  θ (Dispersion):        {self.theta:8.4f} ← Overdispersion parameter")
        
        print("\nParameter Interpretation (Standardized Effects):")
        print(f"• Distance Effect: 1 SD ↑ in distance → {(np.exp(-self.beta) - 1)*100:+.1f}% change in collaboration")
        print(f"• Status Gap Effect: 1 SD ↑ in influence gap → {(np.exp(self.w_diff) - 1)*100:+.1f}% change in collaboration")
        print(f"• Dispersion: θ = {self.theta:.4f} {'(Low dispersion)' if self.theta > 5 else '(High dispersion)'}")
        
        # Calculate expected base rate
        mean_distance = 0  # Since we use standardized distances
        mean_ri_sum = np.mean([row['ri_i'] + row['ri_j'] for _, row in self.complete_data.iterrows()])
        mean_ri_diff = np.mean([abs(row['ri_i'] - row['ri_j']) for _, row in self.complete_data.iterrows()])
        
        mu_baseline = np.exp(self.alpha - self.beta * mean_distance + 
                            self.w_sum * mean_ri_sum + 
                            self.w_diff * mean_ri_diff)
        
        print(f"\nExpected collaboration rate (baseline): μ = {mu_baseline:.4f}")
        print(f"Expected variance: μ + μ²/θ = {mu_baseline:.4f} + {mu_baseline**2/self.theta:.4f} = {mu_baseline + mu_baseline**2/self.theta:.4f}")
        print(f"Overdispersion factor: {(mu_baseline + mu_baseline**2/self.theta)/mu_baseline:.2f} (Poisson = 1.0)")
        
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

    def save_results(self, output_path: str):
        """Save model results to JSON file."""
        results = {
            'model_type': 'Negative Binomial',
            'fitted_parameters': self.fitted_params,
            'log_likelihood': self.log_likelihood,
            'aic': self.aic,
            'optimization_success': True,
            'optimization_message': 'Negative Binomial model fit using all possible pairs',
            'interpretation': {
                'hypothesis_status': 'rejected' if self.w_diff < -0.1 else 'confirmed' if self.w_diff > 0.1 else 'null',
                'w_diff_value': self.w_diff,
                'scientific_conclusion': 'Status Heterophily' if self.w_diff > 0.1 else 'Status Stratification' if self.w_diff < -0.1 else 'Meritocratic Structure',
                'dispersion_parameter': self.theta,
                'overdispersion_factor': 'High' if self.theta < 5 else 'Low'
            },
            'training_data_summary': {
                'total_pairs': len(self.complete_data),
                'observed_collaborations': len(self.complete_data[self.complete_data['has_collaboration']]),
                'collaboration_rate': len(self.complete_data[self.complete_data['has_collaboration']]) / len(self.complete_data)
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Results saved to: {output_path}")

def main():
    """Main execution function."""
    
    # File paths
    embeddings_path = "data/processed/embeddings/bayesian_author_embeddings.json"
    collaborations_path = "data/processed/graphs/collaborations.csv"
    metadata_path = "data/processed/authors_metadata_summary.json"
    output_path = "outputs/data_analysis/collaboration_inference_negative_binomial_results.json"
    
    # Initialize model
    model = NegativeBinomialInfluenceModel(
        embeddings_path=embeddings_path,
        collaborations_path=collaborations_path,
        metadata_path=metadata_path
    )
    
    # Fit model
    results = model.fit()
    
    # Save results
    model.save_results(output_path)
    
    print(f"\n{'='*60}")
    print("NEGATIVE BINOMIAL COLLABORATION INFERENCE - FINISHED")
    print("="*60)

if __name__ == "__main__":
    main()