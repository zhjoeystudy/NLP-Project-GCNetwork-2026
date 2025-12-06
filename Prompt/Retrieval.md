# Data Retrieval Documentation

## Overview

This document outlines the process of utilizing the Semantic Scholar API to retrieve all required data from Markdown files containing author IDs. The input format provides author IDs directly in URLs, eliminating the need for name searching or affiliation validation. The workflow involves parsing author IDs from markdown files, direct data fetching, and preparation for subsequent graph construction and Bayesian analysis.

## Prerequisites

### Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

Key dependencies include:
- `semanticscholar` - Official Semantic Scholar Python library
- `requests` - HTTP library for API calls
- `json` - Data format handling
- `tqdm` - Progress bars for long-running operations
- `pandas` - Data manipulation
- `re` - Regular expressions for URL parsing

### Input File Format

The input is a markdown file (e.g., `src/Namelist_Semantic Scholar.md`) with the following format:

```markdown
[Yunlong Guo | Semantic Scholar](https://www.semanticscholar.org/author/Yunlong-Guo/2151757)

[Qianli Chen | Semantic Scholar](https://www.semanticscholar.org/author/Qianli-Chen/48772033)

[Yanfeng Shen | Semantic Scholar](https://www.semanticscholar.org/author/Yanfeng-Shen/2256940127) & [Yanfeng Shen | Semantic Scholar](https://www.semanticscholar.org/author/Yanfeng-Shen/2335549686)
```

### Configuration

Create a `config.py` file with the following structure:

```python
# Input markdown file containing author URLs
FACULTY_LIST_FILE = "src/Namelist_Semantic Scholar.md"

# Data storage paths
DATA_RAW_S2 = "data/raw/s2"
DATA_PROCESSED_S2 = "data/processed/s2"
```

## Input Parsing

### 1. Author ID Extraction from URLs

The first step is to parse author IDs directly from the markdown URLs:

```python
import re
from urllib.parse import urlparse
from typing import List, Tuple, Optional

def extract_author_ids_from_markdown(file_path: str) -> List[Tuple[str, List[str]]]:
    """
    Parse author IDs from markdown file containing Semantic Scholar URLs
    
    Returns:
        List of tuples: (author_name, [author_id1, author_id2])
    """
    authors_data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Pattern to match markdown links with author URLs
    # Matches: [Name | Semantic Scholar](URL)
    pattern = r'\[([^\|\]]+)\|[^\]]*\]\((https://www\.semanticscholar\.org/author/[^)]+)\)'
    
    matches = re.findall(pattern, content)
    
    # Group by author name to handle multiple URLs per author
    author_groups = {}
    for name, url in matches:
        name = name.strip()
        # Extract author ID from URL
        author_id = url.split('/')[-1]
        
        if name not in author_groups:
            author_groups[name] = []
        author_groups[name].append(author_id)
    
    # Convert to list of tuples
    for name, ids in author_groups.items():
        authors_data.append((name, ids))
    
    return authors_data

# Example usage:
authors_data = extract_author_ids_from_markdown("src/Namelist_Semantic Scholar.md")
print(f"Found {len(authors_data)} authors")
for name, ids in authors_data[:3]:
    print(f"{name}: {ids}")
```

### 2. Handling Multiple Author IDs

Some authors may have multiple IDs connected by "&&" in the input:

```python
def parse_multiple_author_ids(line: str) -> List[str]:
    """
    Parse author IDs from a line that may contain multiple URLs
    Handles both individual URLs and && connections
    """
    # Pattern to extract all Semantic Scholar URLs from a line
    url_pattern = r'https://www\.semanticscholar\.org/author/[^)]+'
    urls = re.findall(url_pattern, line)
    
    author_ids = []
    for url in urls:
        author_id = url.split('/')[-1]
        author_ids.append(author_id)
    
    return author_ids

def extract_author_from_markdown_line(line: str) -> Tuple[str, List[str]]:
    """
    Extract author name and IDs from a single markdown line
    """
    # Pattern to match: [Author Name | Semantic Scholar](URL)
    name_pattern = r'\[([^\|\]]+)\|'
    name_match = re.search(name_pattern, line)
    
    if not name_match:
        return None, []
    
    author_name = name_match.group(1).strip()
    author_ids = parse_multiple_author_ids(line)
    
    return author_name, author_ids
```

## Direct API Integration

### 1. Author Data Fetching

Since author IDs are directly available, we can fetch data immediately:

```python
def fetch_author_details(author_id: str, max_papers: int = 500) -> Dict:
    """
    Fetch detailed author information and papers from Semantic Scholar
    """
    try:
        # Get author details with papers using direct author ID
        author_url = f"https://api.semanticscholar.org/graph/v1/author/{author_id}?fields=name,affiliations,papers.title,papers.abstract,papers.authors,papers.year,papers.citationCount,papers.externalIds"
        response = requests.get(author_url)
        
        if response.status_code != 200:
            print(f"Error fetching author details for {author_id}: HTTP {response.status_code}")
            return {}
            
        author_data = response.json()
        
        # Limit papers to avoid excessive data
        papers = author_data.get('papers', [])[:max_papers]
        author_data['papers'] = papers
        
        return author_data
        
    except Exception as e:
        print(f"Error fetching author details for {author_id}: {e}")
        return {}

def fetch_multiple_author_data(author_ids: List[str]) -> Dict:
    """
    Fetch data for multiple author IDs and combine results
    """
    combined_data = {
        'author_ids': author_ids,
        'authors_data': []
    }
    
    for author_id in author_ids:
        author_data = fetch_author_details(author_id)
        if author_data:
            combined_data['authors_data'].append(author_data)
    
    return combined_data
```

### 2. Data Retrieval Parameters

#### API Configuration
- **Base URL**: `https://api.semanticscholar.org/graph/v1/`
- **Rate Limiting**: 1 request per 200ms (implemented with delays)
- **Field Selection**: Specific fields to minimize payload size
- **Paper Limit**: Maximum 500 papers per author

### 3. Error Handling for Direct Fetching

```python
def handle_api_errors(response: requests.Response, author_id: str) -> bool:
    """
    Handle different types of API errors for direct author ID fetching
    """
    if response.status_code == 200:
        return True
    elif response.status_code == 404:
        print(f"Author ID {author_id} not found")
        return False
    elif response.status_code == 401:
        print(f"Authentication required for author {author_id}")
        return False
    elif response.status_code == 429:
        print(f"Rate limit exceeded for author {author_id}")
        return False
    else:
        print(f"HTTP error {response.status_code} for author {author_id}")
        return False

def create_retry_session():
    """Create session with retry logic for direct fetching"""
    session = requests.Session()
    
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    return session
```

## Data Processing and Storage

### 1. Data Format Structure

Each retrieved author is stored as a JSON file with the following structure:

```json
{
  "name": "Author Name",
  "author_ids": ["2151757"],
  "author_data": {
    "authorId": "2151757",
    "name": "Author Name",
    "affiliations": ["Joint Institute", "Shanghai Jiao Tong University"],
    "paperCount": 150,
    "citationCount": 2500,
    "hIndex": 25,
    "papers": [
      {
        "paperId": "abc123",
        "title": "Paper Title",
        "abstract": "Paper abstract...",
        "year": 2020,
        "citationCount": 45,
        "authors": [
          {
            "authorId": "2151757",
            "name": "Author Name"
          },
          {
            "authorId": "789012",
            "name": "Co-author Name"
          }
        ]
      }
    ]
  }
}
```

### 2. File Organization

Data is organized in the following directory structure:

```
data/raw/s2/
├── Yunlong_Guo_2151757.json
├── Qianli_Chen_48772033.json
├── Yanfeng_Shen_2256940127.json
└── ...
```

### 3. Data Export and Processing

```python
def save_author_data(name: str, author_ids: List[str], author_data: Dict):
    """
    Save author data to JSON file using primary author ID
    """
    import os
    
    os.makedirs("data/raw/s2", exist_ok=True)
    primary_id = author_ids[0] if author_ids else "unknown"
    filename = os.path.join("data/raw/s2", f"{name.replace(' ', '_')}_{primary_id}.json")
    
    # Write to JSON file
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump({
            "name": name,
            "author_ids": author_ids,
            "author_data": author_data
        }, f, indent=2, ensure_ascii=False)

def save_batch_authors_data(authors_data: List[Tuple[str, List[str], Dict]]):
    """
    Save batch author data to individual JSON files
    """
    for name, author_ids, author_data in authors_data:
        if author_data:  # Only save if data was successfully fetched
            save_author_data(name, author_ids, author_data)
```

## Main Retrieval Pipeline

### Complete Workflow

```python
def main():
    """
    Main function to fetch data for all faculty members from markdown file
    """
    print("Starting Semantic Scholar data ingestion from markdown file...")
    
    # Step 1: Parse author IDs from markdown file
    print("Parsing author IDs from markdown file...")
    authors_data = extract_author_ids_from_markdown(FACULTY_LIST_FILE)
    print(f"Found {len(authors_data)} authors in the file")
    
    successful_fetches = 0
    failed_fetches = []
    batch_data = []
    
    # Create output directory
    import os
    os.makedirs("data/raw/s2", exist_ok=True)
    
    # Step 2: Fetch data for each author
    for name, author_ids in tqdm(authors_data, desc="Processing authors"):
        try:
            print(f"  Processing {name} (IDs: {author_ids})")
            
            # Try to fetch data for each author ID (in case of multiple IDs)
            author_data = None
            for author_id in author_ids:
                data = fetch_author_details(author_id)
                if data:
                    author_data = data
                    print(f"  ✓ Successfully fetched data for {name} using ID {author_id}")
                    break
            
            if not author_data:
                print(f"  ✗ Failed to fetch data for {name}")
                failed_fetches.append((name, author_ids))
                continue
            
            num_papers = len(author_data.get('papers', []))
            print(f"  Found {num_papers} papers")
            
            # Store batch data for saving
            batch_data.append((name, author_ids, author_data))
            successful_fetches += 1
            
            # Respect rate limits
            import time
            time.sleep(0.2)  # 200ms delay between requests
            
        except Exception as e:
            print(f"  Error processing {name}: {e}")
            failed_fetches.append((name, author_ids))
    
    # Step 3: Save all data
    print("Saving author data...")
    save_batch_authors_data(batch_data)
    
    print(f"\nIngestion complete!")
    print(f"Successfully processed: {successful_fetches}/{len(authors_data)} authors")
    
    if failed_fetches:
        print(f"Failed to process: {', '.join([f[0] for f in failed_fetches])}")

def process_specific_authors(author_names: List[str]):
    """
    Process only specific authors from the markdown file
    """
    all_authors = extract_author_ids_from_markdown(FACULTY_LIST_FILE)
    
    # Filter to only requested authors
    target_authors = []
    for name, author_ids in all_authors:
        if name in author_names:
            target_authors.append((name, author_ids))
    
    print(f"Processing {len(target_authors)} specific authors...")
    
    for name, author_ids in target_authors:
        # Fetch and save data for each target author
        author_data = fetch_author_details(author_ids[0])  # Use primary ID
        if author_data:
            save_author_data(name, author_ids, author_data)
            print(f"✓ Saved data for {name}")
```

## Output Specifications

### 1. File Format
- **Format**: JSON files with UTF-8 encoding
- **Naming Convention**: `{author_name.replace(' ', '_')}_{primary_author_id}.json`
- **Structure**: Nested JSON with author metadata and paper list

### 2. Data Fields

#### Author Metadata
- `name`: Full author name
- `author_ids`: List of Semantic Scholar author IDs (for authors with multiple IDs)
- `author_data`: Detailed author information
  - `authorId`: Primary Semantic Scholar author ID
  - `name`: Full author name
  - `affiliations`: List of institutional affiliations
  - `paperCount`: Total number of papers
  - `citationCount`: Total citation count
  - `hIndex`: H-index value

#### Paper Data
- `title`: Paper title
- `abstract`: Paper abstract (when available)
- `year`: Publication year
- `citationCount`: Paper citation count
- `authors`: List of co-authors with IDs
- `paperId`: Semantic Scholar paper ID
- `externalIds`: External database identifiers

### 3. Directory Structure

```
data/raw/s2/
├── <author_name>_<author_id>.json    # Individual author files
├── retrieval_log.txt                 # Processing log
└── summary.json                      # Collection summary
```

## Usage Instructions

### 1. Complete Data Retrieval

Run the complete retrieval pipeline:

```bash
python fetch_s2_from_markdown.py
```

### 2. Specific Author Processing

For specific authors, modify the main function:

```python
# Process specific authors
process_specific_authors([
    "Yunlong Guo",
    "Qianli Chen",
    "Yanfeng Shen"
])
```

### 3. Resume Interrupted Collection

```python
def resume_collection():
    """Resume collection from where it left off"""
    
    # Get all authors from markdown
    all_authors = extract_author_ids_from_markdown(FACULTY_LIST_FILE)
    
    # Get existing files
    existing_files = set(os.listdir("data/raw/s2"))
    
    # Find authors not yet processed
    remaining_authors = []
    for name, author_ids in all_authors:
        primary_id = author_ids[0]
        expected_filename = f"{name.replace(' ', '_')}_{primary_id}.json"
        
        if expected_filename not in existing_files:
            remaining_authors.append((name, author_ids))
    
    print(f"Resuming with {len(remaining_authors)} remaining authors")
    
    # Process remaining authors (same logic as main())
    for name, author_ids in remaining_authors:
        # Fetch and save logic here
        pass
```

### 4. Validation and Quality Assurance

```python
def validate_collection():
    """Validate the complete data collection"""
    
    data_dir = "data/raw/s2"
    json_files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
    
    total_authors = 0
    total_papers = 0
    
    for json_file in json_files:
        with open(os.path.join(data_dir, json_file), 'r', encoding='utf-8') as f:
            author_data = json.load(f)
        
        # Count papers
        papers = author_data['author_data'].get('papers', [])
        total_authors += 1
        total_papers += len(papers)
    
    print(f"Collection Summary:")
    print(f"- Total authors: {total_authors}")
    print(f"- Total papers: {total_papers}")
    print(f"- Average papers per author: {total_papers/total_authors:.1f}")
    
    return {
        'total_authors': total_authors,
        'total_papers': total_papers,
        'avg_papers_per_author': total_papers/total_authors
    }
```

## Expected Results

After successful completion, the system should produce:

1. **Individual JSON files** for each faculty member in `data/raw/s2/`
2. **High retrieval success rate** (typically 95%+ since author IDs are directly provided)
3. **Complete paper metadata** including titles, abstracts, co-authors, and citations
4. **Direct author ID mapping** without name ambiguity issues
5. **Data validation logs** showing any errors or issues encountered
6. **Summary statistics** on the total data collected

The retrieved data serves as the foundation for subsequent graph construction and Bayesian analysis phases, providing the raw material needed to build collaboration networks and perform influence modeling. The direct ID approach eliminates the uncertainty and complexity of name-based searching, resulting in more reliable and accurate data collection.