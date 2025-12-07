#!/usr/bin/env python3
"""Verification script for Bayesian Author Embeddings"""

import json

def verify_embeddings():
    with open('data/processed/embeddings/bayesian_author_embeddings.json', 'r') as f:
        data = json.load(f)
    
    authors = list(data.keys())
    print(f"Total authors embedded: {len(authors)}")
    
    # Check first few authors
    for i, author in enumerate(authors[:3]):
        author_data = data[author]
        print(f"\nAuthor {i+1}: {author_data['name']}")
        print(f"  Paper count: {author_data['paper_count']}")
        print(f"  Posterior mean length: {len(author_data['posterior_mean'])}")
        print(f"  Posterior cov diagonal length: {len(author_data['posterior_cov_diagonal'])}")
        print(f"  First 5 posterior mean values: {[f'{x:.4f}' for x in author_data['posterior_mean'][:5]]}")

if __name__ == "__main__":
    verify_embeddings()