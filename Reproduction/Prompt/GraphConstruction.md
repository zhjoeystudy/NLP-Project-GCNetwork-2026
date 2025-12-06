
# Graph Construction Documentation

## Overview

This document outlines the pipeline for constructing a faculty collaboration network from raw Semantic Scholar JSON data. The process is designed to handle data inconsistencies (asymmetric collaboration counts) and fragmented author identities (multiple IDs for a single author) using a robust **Two-Step One-Shot** algorithm.

## Directory Structure

The pipeline adheres to the project structure defined in `Structure.md`:

- **Input:** `data/raw/` (Contains cohort subfolders with author JSON files)
- **Output:** `data/processed/graphs/`
- **Source Code:** `src/data/preprocessing/graph_builder.py`

## Construction Algorithm: "Two-Step One-Shot"

To ensure a reliable undirected graph, we utilize a three-phase approach that establishes a ground truth for nodes before calculating edges.

### Phase 1: Node Creation & Global ID Mapping
**Goal:** Establish the set of valid nodes (faculty members) and map all their Semantic Scholar IDs to a single canonical identifier.

1.  **Iterate through all JSON files** in `data/raw/`.
2.  **Extract Canonical Name:** Format the `name` field (e.g., "Yifei Zhu" $\rightarrow$ `Yifei_Zhu`).
3.  **Create Node:** Add `Yifei_Zhu` to the graph.
4.  **Map IDs:** Extract **all** IDs from the `author_ids` list and the `author_data.authorId` field.
    * *Example:* Map `46758486`, `2142420054`, and `2324979272` $\rightarrow$ **all point to** `Yifei_Zhu`.
    * This resolves the "fragmented identity" problem where one author has multiple IDs in the database.

### Phase 2: Directed Collaboration Counting
**Goal:** Scan papers to count how many times each author *claims* a collaboration.

1.  **Re-iterate through all JSON files.**
2.  **For each file (Source Node):**
    * Loop through every paper in `author_data.papers`.
    * Extract co-author IDs.
    * **Resolve IDs:** Use the map from Phase 1 to convert co-author IDs to Canonical Names.
    * **Filter:** Ignore co-authors who are not in our Faculty Node set (external collaborators).
    * **Count:** Increment a directed counter `Count(Source -> Target)` for every valid co-authored paper found.

### Phase 3: Edge Reconciliation
**Goal:** Merge directed counts into a final undirected weighted edge.

1.  **Iterate over unique pairs** `{u, v}` found in Phase 2.
2.  **Compare Counts:** Retrieve `Count(u -> v)` and `Count(v -> u)`.
3.  **Logic:**
    * **Weight:** $W_{u,v} = \max(Count_{u \to v}, Count_{v \to u})$
    * **Inconsistency Flag:** Set `True` if $Count_{u \to v} \neq Count_{v \to u}$.
4.  **Create Edge:** Add undirected edge $(u, v)$ with attributes `weight` and `inconsistent_flag`.

## Data Schema & Handling

### Input Handling
The parser is designed to handle schema variations observed in the raw data:
- **Field Names:** Handles variations like `author_ids` (list) vs `authorId` (string).
- **Paper Lists:** Checks for papers nested in `author_data` or at the top level.

### Output Files

After successful execution, the following files are generated in `data/processed/graphs/`:

#### 1. `faculty_network.graphml`
The primary network file containing all nodes and edges.
- **Node Attributes:** `label` (Display Name).
- **Edge Attributes:** `weight` (Max collaboration count), `inconsistent` (Boolean flag).

#### 2. `collaborations.csv`
A tabular edge list for quick verification and debugging.
```csv
Source,Target,Weight,Is_Inconsistent,Source_Claimed,Target_Claimed
Hua_Bao,Yaping_Dan,11,True,11,2
...
````

#### 3\. `authors_map.json`

A debug file mapping all raw Semantic Scholar IDs to canonical node names.

```json
{
  "46758486": "Yifei_Zhu",
  "2142420054": "Yifei_Zhu",
  ...
}
```

## Usage

This module is designed to be run as a standalone preprocessing step or as part of the larger analysis pipeline.

```python
from src.data.preprocessing.graph_builder import construct_collaboration_network

# Define paths relative to repo root
RAW_DATA_PATH = "data/raw/"
OUTPUT_PATH = "data/processed/graphs/"

# Execute construction
network = construct_collaboration_network(RAW_DATA_PATH, OUTPUT_PATH)
```

