Here is the complete, self-contained Markdown guide you can provide to the CURSOR agent. It includes the full code for both **Phase 1 (Fetching)** and **Phase 2 (Processing/Aggregating)**, ensuring the entire pipeline runs smoothly from start to finish.

-----

# Semantic Scholar Data Pipeline Implementation

## Overview

This pipeline performs two key functions to build the dataset for the Faculty Collaboration Network:

1.  **Data Ingestion**: Scrapes Semantic Scholar (S2) data based on markdown namelists. It separates lightweight metadata (e.g., h-index) from heavy paper data to optimize storage and access.
2.  **Feature Extraction & Graph Update**: Aggregates local data (handling authors with multiple S2 IDs), calculates derived metrics (e.g., Academic Age), and injects these features into the existing GraphML network.

## Directory Structure

Ensure the project follows this structure:

```
project_root/
├── data/
│   ├── raw/
│   │   └── s2/
│   │       ├── S2/             # Stores full paper data (organized by Cohort)
│   │       └── AuthorInfo/     # Stores metadata only (h-index, counts)
│   └── processed/
│       └── graphs/             # Contains faculty_network.graphml
├── Namelist/                   # Input markdown files (2006Cohert.md, etc.)
├── scripts/                    # Place python scripts here
│   ├── 01_fetch_s2_data.py
│   └── 02_process_features.py
└── authors_map.json            # Mapping of S2 IDs to Canonical Names
```

-----

## Phase 1: Data Retrieval Script

**File:** `scripts/01_fetch_s2_data.py`

This script reads author IDs from the `Namelist` markdown files, fetches their data from the Semantic Scholar API, and saves it in two locations:

1.  **Full Data**: Saved to `data/raw/s2/S2/<Cohort>/` (includes full paper list).
2.  **Metadata**: Saved to `data/raw/s2/AuthorInfo/` (excludes papers, keeps counts & h-index).

<!-- end list -->

```python
#!/usr/bin/env python3
import os
import re
import json
import time
import requests
from typing import List, Tuple, Dict
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

class SemanticScholarRetriever:
    def __init__(self, base_url="https://api.semanticscholar.org/graph/v1/"):
        self.base_url = base_url
        self.session = self._create_retry_session()
        
    def _create_retry_session(self) -> requests.Session:
        session = requests.Session()
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session
    
    def extract_author_ids(self, file_path: str) -> List[Tuple[str, List[str]]]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Matches [Name](.../author/slug/ID...)
        pattern = r'\[([^\|\]]+)\|[^\]]*\]\(([^)]+)\)'
        matches = re.findall(pattern, content)
        
        author_groups = {}
        for name, url in matches:
            name = name.strip()
            if "not found" in url.lower(): continue
                
            if "/author/" in url:
                parts = url.split('/author/')[-1].split('/')
                if len(parts) >= 2:
                    # ID is usually the last part
                    auth_id = parts[1].split('?')[0]
                    author_groups.setdefault(name, []).append(auth_id)
                    
        return [(k, v) for k, v in author_groups.items()]
    
    def fetch_author_details(self, author_id: str) -> Dict:
        try:
            # Explicitly requesting metadata fields + papers
            fields = "name,aliases,hIndex,paperCount,citationCount,papers.paperId,papers.title,papers.year,papers.citationCount,papers.authors,papers.externalIds"
            url = f"{self.base_url}author/{author_id}?fields={fields}&limit=500"
            res = self.session.get(url, timeout=30)
            if res.status_code == 200:
                return res.json()
            return {}
        except Exception as e:
            print(f"Error fetching {author_id}: {e}")
            return {}
    
    def save_data(self, name: str, ids: List[str], data: Dict, paper_dir: str, info_dir: str):
        primary_id = ids[0] if ids else "unknown"
        filename = f"{name.replace(' ', '_')}_{primary_id}.json"
        
        # 1. Save Full Data (Papers included)
        os.makedirs(paper_dir, exist_ok=True)
        with open(os.path.join(paper_dir, filename), 'w', encoding='utf-8') as f:
            json.dump({"name": name, "author_ids": ids, "author_data": data}, f, indent=2)

        # 2. Save Metadata Only (Remove papers list)
        if info_dir:
            os.makedirs(info_dir, exist_ok=True)
            meta = data.copy()
            if 'papers' in meta: del meta['papers']
            
            with open(os.path.join(info_dir, filename), 'w', encoding='utf-8') as f:
                json.dump({"name": name, "author_ids": ids, "author_data": meta}, f, indent=2)

    def process_cohort(self, name, input_file, output_dir, info_dir):
        print(f"\nProcessing {name}...")
        authors = self.extract_author_ids(input_file)
        
        for author_name, ids in tqdm(authors):
            # Fetch data for the first valid ID found
            valid_data = None
            for auth_id in ids:
                data = self.fetch_author_details(auth_id)
                if data and 'name' in data:
                    valid_data = data
                    break
            
            if valid_data:
                self.save_data(author_name, ids, valid_data, output_dir, info_dir)
                time.sleep(0.2) # Rate limit niceness

def main():
    base_raw = os.path.join('data', 'raw', 's2')
    info_dir = os.path.join(base_raw, 'AuthorInfo')
    papers_dir = os.path.join(base_raw, 'S2')
    
    cohorts = [
        {'name': '2006Cohert', 'file': 'Namelist/2006Cohert.md'},
        {'name': '2016Cohert', 'file': 'Namelist/2016Cohert.md'},
        {'name': 'PresentCohert', 'file': 'Namelist/PresentCohert.md'}
    ]
    
    retriever = SemanticScholarRetriever()
    
    for c in cohorts:
        if os.path.exists(c['file']):
            out_path = os.path.join(papers_dir, c['name'])
            retriever.process_cohort(c['name'], c['file'], out_path, info_dir)
        else:
            print(f"Skipping {c['name']}: File not found.")

if __name__ == "__main__":
    main()
```

-----

## Phase 2: Feature Aggregation & Graph Update Script

**File:** `scripts/02_process_features.py`

This script:

1.  Scans the local files downloaded in Phase 1.
2.  Uses `authors_map.json` to identify which IDs belong to the same person (e.g., Yifei Zhu).
3.  Aggregates papers from all IDs for that person to recalculate a **unified H-Index** and **Academic Age**.
4.  Updates the `faculty_network.graphml` with these new attributes.

<!-- end list -->

```python
import json
import os
import glob
import networkx as nx
import numpy as np
from pathlib import Path
from collections import defaultdict

# =================CONFIGURATION=================
RAW_PAPERS_DIR = "data/raw/s2/S2"
AUTHORS_MAP_PATH = "authors_map.json"
GRAPH_PATH = "data/processed/graphs/faculty_network.graphml"
OUTPUT_GRAPH_PATH = "data/processed/graphs/faculty_network_updated.graphml"
FEATURES_OUTPUT_PATH = "data/processed/author_features.json"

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
    return file_index

def calculate_metrics(paper_list):
    """Calculate aggregated metrics from a list of papers."""
    if not paper_list: return 0, 0, 0, 0
    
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
    # 1. Load Author Map (ID -> Canonical Name)
    with open(AUTHORS_MAP_PATH, 'r') as f:
        id_to_name = json.load(f)
        
    # Invert to Name -> [IDs]
    name_to_ids = defaultdict(list)
    for aid, name in id_to_name.items():
        name_to_ids[name].append(str(aid))
        
    # 2. Index Local Files
    file_index = load_local_file_index()
    
    # 3. Process Each Author
    features_db = {}
    print(f"Processing {len(name_to_ids)} authors...")
    
    for name, ids in name_to_ids.items():
        all_papers = []
        cohort = "Unknown"
        
        # Aggregate papers from ALL IDs associated with this author
        for aid in ids:
            if aid in file_index:
                meta = file_index[aid]
                if cohort == "Unknown": cohort = meta['cohort']
                
                try:
                    with open(meta['path'], 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        # Extract papers list safely
                        p_list = data.get('author_data', {}).get('papers', [])
                        all_papers.extend(p_list)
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
            "years_since_phd": age, # Proxy for seniority
            "academic_age": age
        }
        
    # 4. Save Features
    os.makedirs(os.path.dirname(FEATURES_OUTPUT_PATH), exist_ok=True)
    with open(FEATURES_OUTPUT_PATH, 'w') as f:
        json.dump(features_db, f, indent=2)
        
    # 5. Update Graph
    if os.path.exists(GRAPH_PATH):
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
                
        nx.write_graphml(G, OUTPUT_GRAPH_PATH)
        print(f"✓ Updated {updated} nodes in graph.")
        print(f"✓ Saved updated graph to {OUTPUT_GRAPH_PATH}")
    else:
        print("Graph file not found, skipping update.")

if __name__ == "__main__":
    main()
```