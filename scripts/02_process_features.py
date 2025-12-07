#!/usr/bin/env python3
"""
Phase 2: Feature Aggregation & Graph Update Script

This script:
1. Scans the local files downloaded in Phase 1
2. Uses authors_map.json to identify which IDs belong to the same person
3. Aggregates papers from all IDs for that person to recalculate unified H-Index and Academic Age
4. Updates the faculty_network.graphml with these new attributes
"""

import json
import os
import glob
import networkx as nx
import numpy as np
from pathlib import Path
from collections import defaultdict
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# =================CONFIGURATION=================
# Updated to match current repository structure
RAW_PAPERS_DIR = "data/raw/s2/S2"
RAW_METADATA_DIR = "data/raw/s2/AuthorInfo"
AUTHORS_MAP_PATH = "data/processed/graphs/authors_map.json"
GRAPH_PATH = "data/processed/graphs/faculty_network.graphml"
OUTPUT_GRAPH_PATH = "data/processed/graphs/faculty_network_updated.graphml"
FEATURES_OUTPUT_PATH = "data/processed/author_features.json"

# Map cohort directories to actual cohort names
COHORT_MAP = {
    "2006Cohert": "2006-2016",
    "2016Cohert": "2016-2025", 
    "PresentCohert": "2025-"
}
# ===============================================

def load_local_file_index():
    """Index all downloaded JSONs by Author ID."""
    print(f"Indexing local files in {RAW_PAPERS_DIR}...")
    file_index = {}
    
    # Search for JSON files recursively
    files = glob.glob(os.path.join(RAW_PAPERS_DIR, "**", "*.json"), recursive=True)
    
    for fpath in files:
        # Parent folder tells us the Cohort
        parent = os.path.basename(os.path.dirname(fpath))
        cohort = COHORT_MAP.get(parent, "Unknown")
        
        # Attempt to parse ID from filename (Name_ID.json)
        fname = os.path.basename(fpath)
        try:
            if "_" in fname:
                aid = fname.rsplit('_', 1)[1].replace('.json', '')
                file_index[aid] = {'path': fpath, 'cohort': cohort}
        except:
            pass
    
    print(f"Found {len(file_index)} author files")
    return file_index

def calculate_metrics(paper_list):
    """Calculate aggregated metrics from a list of papers."""
    if not paper_list: 
        return 0, 0, 0, 0
    
    # Deduplicate by paperId
    unique_papers = {p['paperId']: p for p in paper_list if 'paperId' in p}
    papers = list(unique_papers.values())
    
    total_papers = len(papers)
    
    # Citations & H-Index
    cites = sorted([p.get('citationCount', 0) or 0 for p in papers], reverse=True)
    total_citations = sum(cites)
    h_index = sum(1 for i, c in enumerate(cites) if c >= i + 1)
    
    # Academic Age (2025 - First Paper Year)
    years = [p.get('year') for p in papers if p.get('year') and 1960 < p.get('year') <= 2025]
    age = (2025 - min(years)) if years else 0
    
    return h_index, total_papers, total_citations, age

def main():
    print("=== Phase 2: Feature Aggregation & Graph Update ===")
    
    # 1. Load Author Map (ID -> Canonical Name)
    if not os.path.exists(AUTHORS_MAP_PATH):
        print(f"Error: Author map file not found at {AUTHORS_MAP_PATH}")
        return
    
    with open(AUTHORS_MAP_PATH, 'r') as f:
        id_to_name = json.load(f)
        
    print(f"Loaded {len(id_to_name)} author mappings")
    
    # Invert to Name -> [IDs]
    name_to_ids = defaultdict(list)
    for aid, name in id_to_name.items():
        name_to_ids[name].append(str(aid))
    
    # 2. Index Local Files
    file_index = load_local_file_index()
    
    # 3. Process Each Author
    features_db = {}
    print(f"Processing {len(name_to_ids)} authors...")
    
    processed_count = 0
    for name, ids in name_to_ids.items():
        all_papers = []
        cohort = "Unknown"
        
        # Aggregate papers from ALL IDs associated with this author
        for aid in ids:
            if aid in file_index:
                meta = file_index[aid]
                if cohort == "Unknown": 
                    cohort = meta['cohort']
                
                try:
                    with open(meta['path'], 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        # Extract papers list safely
                        p_list = data.get('author_data', {}).get('papers', [])
                        if p_list:
                            all_papers.extend(p_list)
                            processed_count += 1
                except Exception as e:
                    print(f"Error reading {aid}: {e}")
        
        # Calculate Unified Metrics
        h, n_p, n_c, age = calculate_metrics(all_papers)
        
        features_db[name] = {
            "name": name.replace("_", " "),
            "cohort": cohort,
            "h_index": h,
            "total_papers": n_p,
            "total_citations": n_c,
            "years_since_phd": age,  # Proxy for seniority
            "academic_age": age
        }
    
    print(f"Successfully processed {processed_count} author files")
    print(f"Generated features for {len(features_db)} authors")
        
    # 4. Save Features
    os.makedirs(os.path.dirname(FEATURES_OUTPUT_PATH), exist_ok=True)
    with open(FEATURES_OUTPUT_PATH, 'w') as f:
        json.dump(features_db, f, indent=2)
    
    print(f"✓ Saved author features to {FEATURES_OUTPUT_PATH}")
        
    # 5. Update Graph
    if os.path.exists(GRAPH_PATH):
        print(f"Loading graph from {GRAPH_PATH}...")
        G = nx.read_graphml(GRAPH_PATH)
        updated = 0
        
        for node in G.nodes():
            if node in features_db:
                feats = features_db[node]
                G.nodes[node]['h_index'] = int(feats['h_index'])
                G.nodes[node]['total_papers'] = int(feats['total_papers'])
                G.nodes[node]['total_citations'] = int(feats['total_citations'])
                G.nodes[node]['academic_age'] = int(feats['academic_age'])
                G.nodes[node]['cohort'] = str(feats['cohort'])
                updated += 1
                
        # Ensure output directory exists
        os.makedirs(os.path.dirname(OUTPUT_GRAPH_PATH), exist_ok=True)
        nx.write_graphml(G, OUTPUT_GRAPH_PATH)
        print(f"✓ Updated {updated} nodes in graph")
        print(f"✓ Saved updated graph to {OUTPUT_GRAPH_PATH}")
    else:
        print(f"Graph file not found at {GRAPH_PATH}, skipping update")
        
    print("=== Phase 2 Complete ===")

if __name__ == "__main__":
    main()