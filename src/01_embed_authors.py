#!/usr/bin/env python3
"""
Author Embedding Module for Faculty Collaboration Analysis Pipeline
Uses SciBERT to convert paper titles into semantic vectors and applies 
Bayesian inference to estimate each author's research interest as a probability distribution.
"""

import os
import sys
import json
import numpy as np
import torch
from typing import Dict, List, Tuple
from pathlib import Path
from tqdm import tqdm
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

try:
    from transformers import AutoModel, AutoTokenizer
    import torch.nn.functional as F
except ImportError as e:
    print(f"Required packages not installed: {e}")
    print("Please install: pip install transformers torch")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BayesianAuthorEmbedder:
    def __init__(self, model_name: str = "allenai/scibert_scivocab_uncased"):
        """
        Initialize the Bayesian Author Embedder with SciBERT model
        
        Args:
            model_name: Hugging Face model name for SciBERT
        """
        self.model_name = model_name
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        self.load_model()
        
    def _get_device(self) -> torch.device:
        """Determine the best available device (CUDA, MPS, or CPU)"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info("Using CUDA GPU")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using MPS (Apple Silicon)")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU")
        return device
    
    def load_model(self):
        """Load the SciBERT model and tokenizer"""
        try:
            logger.info(f"Loading SciBERT model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def embed_texts_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts using SciBERT in batches to avoid OOM errors
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to process in each batch
            
        Returns:
            numpy array of embeddings (num_texts x embedding_dim)
        """
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**encoded)
                # Use [CLS] token embedding (first token)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                all_embeddings.append(batch_embeddings)
        
        return np.vstack(all_embeddings)
    
    def compute_global_prior(self, all_titles: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute global prior (μ₀, Σ₀) from all paper titles in the dataset
        
        Args:
            all_titles: List of all paper titles from all authors
            
        Returns:
            Tuple of (mean_vector, covariance_matrix)
        """
        logger.info(f"Computing global prior from {len(all_titles)} paper titles")
        
        # Embed all titles
        embeddings = self.embed_texts_batch(all_titles)
        
        # Compute mean
        global_mean = np.mean(embeddings, axis=0)
        
        # Compute covariance with regularization
        global_cov = np.cov(embeddings.T)
        
        # Add regularization term to ensure invertibility
        regularization = 1e-4 * np.eye(global_cov.shape[0])
        global_cov += regularization
        
        logger.info(f"Global prior computed - Mean norm: {np.linalg.norm(global_mean):.4f}")
        
        return global_mean, global_cov
    
    def compute_author_posterior(self, author_embeddings: np.ndarray, 
                               global_mean: np.ndarray, global_cov: np.ndarray,
                               noise_variance: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute author's posterior distribution using conjugate Gaussian formula
        
        Args:
            author_embeddings: Embeddings of author's papers (n_papers x embedding_dim)
            global_mean: Global prior mean μ₀
            global_cov: Global prior covariance Σ₀
            noise_variance: Assumed noise variance for single paper
            
        Returns:
            Tuple of (posterior_mean, posterior_cov_diagonal)
        """
        n_papers = author_embeddings.shape[0]
        
        if n_papers == 0:
            # No papers - return global prior
            return global_mean.copy(), np.diag(global_cov)
        
        # Compute author's paper mean
        author_mean = np.mean(author_embeddings, axis=0)
        
        # Compute noise covariance matrix
        noise_cov = noise_variance * np.eye(author_embeddings.shape[1])
        noise_inv = np.linalg.inv(noise_cov)
        
        # Compute global prior inverse
        global_inv = np.linalg.inv(global_cov)
        
        # Conjugate Gaussian update formulas
        # Λ_post = Σ₀⁻¹ + n · Σ_noise⁻¹
        posterior_precision = global_inv + n_papers * noise_inv
        
        # μ_post = Σ_post · (Σ₀⁻¹μ₀ + n · Σ_noise⁻¹ · ē)
        posterior_cov = np.linalg.inv(posterior_precision)
        posterior_mean = posterior_cov @ (global_inv @ global_mean + n_papers * noise_inv @ author_mean)
        
        # Return posterior mean and diagonal of covariance
        return posterior_mean, np.diag(posterior_cov)
    
    def load_authors_data(self, authors_map_path: str, data_dir: str) -> Dict:
        """
        Load authors data from JSON files and aggregate by canonical name
        
        Args:
            authors_map_path: Path to authors_map.json
            data_dir: Directory containing S2 data (S2/{cohort}/)
            
        Returns:
            Dictionary mapping canonical names to their paper titles
        """
        # Load authors map
        with open(authors_map_path, 'r') as f:
            authors_map = json.load(f)
        
        logger.info(f"Loaded {len(authors_map)} author mappings")
        
        # Reverse map to group by canonical name
        canonical_to_ids = {}
        for author_id, canonical_name in authors_map.items():
            if canonical_name not in canonical_to_ids:
                canonical_to_ids[canonical_name] = []
            canonical_to_ids[canonical_name].append(author_id)
        
        logger.info(f"Found {len(canonical_to_ids)} canonical authors")
        
        # Collect paper titles for each canonical author
        authors_papers = {}
        
        # Scan all cohort directories
        s2_dir = Path(data_dir) / "S2"
        cohort_dirs = ["2006Cohert", "2016Cohert", "PresentCohert"]
        
        for cohort in cohort_dirs:
            cohort_path = s2_dir / cohort
            if not cohort_path.exists():
                logger.warning(f"Cohort directory not found: {cohort_path}")
                continue
                
            logger.info(f"Processing {cohort} cohort")
            
            # Process each author file in cohort
            for author_file in tqdm(list(cohort_path.glob("*.json")), desc=f"Files in {cohort}"):
                # Parse canonical name from filename
                filename = author_file.stem  # filename without .json
                parts = filename.rsplit('_', 1)  # Split on last underscore
                if len(parts) == 2:
                    canonical_name, author_id = parts
                    
                    # Check if this author belongs to our canonical mapping
                    if author_id in authors_map and authors_map[author_id] == canonical_name:
                        try:
                            # Load author data
                            with open(author_file, 'r', encoding='utf-8') as f:
                                author_data = json.load(f)
                            
                            # Extract paper titles
                            papers = author_data.get('author_data', {}).get('papers', [])
                            titles = [paper.get('title', '') for paper in papers if paper.get('title')]
                            
                            if canonical_name not in authors_papers:
                                authors_papers[canonical_name] = []
                            authors_papers[canonical_name].extend(titles)
                            
                        except Exception as e:
                            logger.warning(f"Error processing {author_file}: {e}")
        
        # Remove empty entries
        authors_papers = {k: v for k, v in authors_papers.items() if v}
        
        logger.info(f"Collected papers for {len(authors_papers)} authors")
        
        return authors_papers
    
    def embed_authors(self, authors_papers: Dict, batch_size: int = 32) -> Dict:
        """
        Generate Bayesian embeddings for all authors
        
        Args:
            authors_papers: Dictionary mapping author names to their paper titles
            batch_size: Batch size for embedding
            
        Returns:
            Dictionary with author embeddings and metadata
        """
        # Collect all titles for global prior computation
        all_titles = []
        for titles in authors_papers.values():
            all_titles.extend(titles)
        
        logger.info(f"Total papers across all authors: {len(all_titles)}")
        
        # Compute global prior
        global_mean, global_cov = self.compute_global_prior(all_titles)
        
        # Embed each author's papers and compute posterior
        author_embeddings = {}
        
        for author_name, titles in tqdm(authors_papers.items(), desc="Processing authors"):
            if not titles:  # Skip authors with no titles
                continue
                
            try:
                # Embed author's papers
                author_embs = self.embed_texts_batch(titles, batch_size=batch_size)
                
                # Compute posterior distribution
                posterior_mean, posterior_cov_diag = self.compute_author_posterior(
                    author_embs, global_mean, global_cov
                )
                
                # Store results
                author_embeddings[author_name] = {
                    "name": author_name.replace('_', ' '),
                    "paper_count": len(titles),
                    "posterior_mean": posterior_mean.tolist(),
                    "posterior_cov_diagonal": posterior_cov_diag.tolist()
                }
                
            except Exception as e:
                logger.warning(f"Error processing author {author_name}: {e}")
                continue
        
        return author_embeddings
    
    def save_embeddings(self, embeddings: Dict, output_path: str):
        """
        Save author embeddings to JSON file
        
        Args:
            embeddings: Dictionary of author embeddings
            output_path: Path to save the embeddings
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(embeddings, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved embeddings for {len(embeddings)} authors to {output_path}")


def main():
    """Main execution function"""
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    authors_map_path = os.path.join(base_dir, "data", "processed", "graphs", "authors_map.json")
    data_dir = os.path.join(base_dir, "data", "raw", "s2")
    output_path = os.path.join(base_dir, "data", "processed", "embeddings", "bayesian_author_embeddings.json")
    
    # Check if input files exist
    if not os.path.exists(authors_map_path):
        logger.error(f"Authors map file not found: {authors_map_path}")
        return
    
    if not os.path.exists(data_dir):
        logger.error(f"Data directory not found: {data_dir}")
        return
    
    try:
        # Initialize embedder
        embedder = BayesianAuthorEmbedder()
        
        # Load authors data
        authors_papers = embedder.load_authors_data(authors_map_path, data_dir)
        
        if not authors_papers:
            logger.error("No author data found")
            return
        
        # Generate embeddings
        embeddings = embedder.embed_authors(authors_papers)
        
        if not embeddings:
            logger.error("No embeddings generated")
            return
        
        # Save results
        embedder.save_embeddings(embeddings, output_path)
        
        # Print verification statistics
        total_papers = sum(len(titles) for titles in authors_papers.values())
        global_mean_norm = np.linalg.norm(np.mean([emb['posterior_mean'] for emb in embeddings.values()], axis=0))
        
        print("\n=== Verification Statistics ===")
        print(f"Total unique papers embedded: {total_papers}")
        print(f"Norm of the Global Prior Mean: {global_mean_norm:.4f}")
        
        # Sample author
        sample_author = list(embeddings.keys())[0]
        sample_data = embeddings[sample_author]
        print(f"Sample author: {sample_data['name']}")
        print(f"Paper Count: {sample_data['paper_count']}")
        print(f"Posterior Mean (first 5 values): {[f'{x:.4f}' for x in sample_data['posterior_mean'][:5]]}")
        
        logger.info("Bayesian Author Embedding completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main()