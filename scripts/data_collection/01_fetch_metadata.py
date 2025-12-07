#!/usr/bin/env python3
"""
Phase 1: Author Metadata Retrieval Script
Fetches only essential author metadata (H-index, citation counts, academic age) 
from namelist markdown files and saves to AuthorInfo directory.
"""

import os
import sys
import re
import json
import time
import requests
from typing import List, Tuple, Dict
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Add project root to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

try:
    from config import Config, get_config
except ImportError:
    # Fallback if config is not available
    Config = None
    def get_config():
        return Config()


class MetadataRetriever:
    def __init__(self, base_url="https://api.semanticscholar.org/graph/v1/"):
        self.base_url = base_url
        self.session = self._create_retry_session()
        self.rate_limit_delay = 1.0  # Start with 1 second delay
        self.max_rate_limit_delay = 10.0  # Max 10 seconds delay
        self.request_count = 0
        self.success_count = 0
        
    def _create_retry_session(self) -> requests.Session:
        """Create session with retry logic for robust API calls"""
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
    
    def extract_author_ids_from_markdown(self, file_path: str) -> List[Tuple[str, List[str]]]:
        """
        Parse author IDs from markdown file containing Semantic Scholar URLs
        
        Returns:
            List of tuples: (author_name, [author_id1, author_id2])
        """
        authors_data = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Pattern to match markdown links with author URLs
        # Handles both individual URLs and && connections
        pattern = r'\[([^\|\]]+)\|[^\]]*\]\(([^)]+)\)'
        
        matches = re.findall(pattern, content)
        
        # Group by author name to handle multiple URLs per author
        author_groups = {}
        for name, url in matches:
            name = name.strip()
            
            # Skip if URL contains "Not found" or similar
            if "not found" in url.lower():
                continue
                
            # Extract author ID from URL
            if "/author/" in url:
                # Parse: https://www.semanticscholar.org/author/Name-Slug/1234567
                # Need to get the part after the name slug (1234567)
                parts = url.split('/author/')[-1].split('/')
                if len(parts) >= 2:
                    author_id = parts[1].split('?')[0]  # Get the numeric ID part
                else:
                    # Fallback: try to extract any numeric pattern
                    numeric_pattern = re.search(r'/(\d+)', url)
                    if numeric_pattern:
                        author_id = numeric_pattern.group(1)
                    else:
                        continue  # Skip if no valid ID found
                
                if name not in author_groups:
                    author_groups[name] = []
                author_groups[name].append(author_id)
        
        # Convert to list of tuples
        for name, ids in author_groups.items():
            authors_data.append((name, ids))
        
        return authors_data
    
    def fetch_author_metadata(self, author_id: str) -> Dict:
        """
        Fetch only essential author metadata (H-index, citation counts, academic age, etc.)
        for Phase 1 - metadata retrieval
        """
        self.request_count += 1
        
        for attempt in range(3):  # Try up to 3 times
            try:
                # Get author metadata without papers for Phase 1
                fields = "name,affiliations,paperCount,citationCount,hIndex,externalIds,homepage"
                author_url = f"{self.base_url}author/{author_id}?fields={fields}"
                
                response = self.session.get(author_url, timeout=30)
                
                if response.status_code == 200:
                    author_data = response.json()
                    self.success_count += 1
                    
                    # Calculate academic age from papers if available
                    # First get papers to determine first and last paper years
                    papers_fields = "papers.year"
                    papers_url = f"{self.base_url}author/{author_id}?fields={papers_fields}"
                    
                    papers_response = self.session.get(papers_url, timeout=30)
                    if papers_response.status_code == 200:
                        papers_data = papers_response.json()
                        papers = papers_data.get('papers', [])
                        
                        if papers:
                            years = [paper.get('year') for paper in papers if paper.get('year')]
                            if years:
                                author_data['first_paper_year'] = min(years)
                                author_data['last_paper_year'] = max(years)
                                author_data['academic_age'] = max(years) - min(years) + 1
                    
                    # Reset delay on successful request
                    self.rate_limit_delay = max(1.0, self.rate_limit_delay * 0.9)
                    return author_data
                    
                elif response.status_code == 429:  # Rate limit
                    # Exponential backoff for rate limiting
                    wait_time = self.rate_limit_delay * (2 ** attempt)
                    print(f"  Rate limited for {author_id}, waiting {wait_time:.1f}s (attempt {attempt + 1}/3)")
                    time.sleep(wait_time)
                    self.rate_limit_delay = min(self.max_rate_limit_delay, self.rate_limit_delay * 1.5)
                    continue
                    
                else:
                    print(f"Error fetching author metadata for {author_id}: HTTP {response.status_code}")
                    return {}
                    
            except Exception as e:
                if attempt == 2:  # Last attempt
                    print(f"Error fetching author metadata for {author_id} after 3 attempts: {e}")
                    return {}
                else:
                    wait_time = self.rate_limit_delay * (2 ** attempt)
                    print(f"Error for {author_id}, retrying in {wait_time:.1f}s (attempt {attempt + 1}/3)")
                    time.sleep(wait_time)
                    continue
        
        return {}
    
    def save_metadata(self, name: str, author_ids: List[str], metadata: Dict, output_dir: str):
        """
        Save author metadata to JSON file using primary author ID
        """
        os.makedirs(output_dir, exist_ok=True)
            
        primary_id = author_ids[0] if author_ids else "unknown"
        filename = os.path.join(output_dir, f"{name.replace(' ', '_')}_{primary_id}.json")
        
        # Write metadata to JSON file
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "name": name,
                "author_ids": author_ids,
                "metadata": metadata
            }, f, indent=2, ensure_ascii=False)
        
        return filename
    
    def process_cohort(self, cohort_name: str, input_file: str, output_dir: str, resume_from: int = None):
        """
        Process a single cohort file for metadata retrieval
        resume_from: Start processing from this author index (1-based)
        """
        print(f"\n=== Processing {cohort_name} Cohort ===")
        print(f"Input file: {input_file}")
        print(f"Output directory: {output_dir}")
        
        # Step 1: Parse author IDs from markdown file
        print("Parsing author IDs from markdown file...")
        authors_data = self.extract_author_ids_from_markdown(input_file)
        print(f"Found {len(authors_data)} authors in the file")
        
        # Determine start index for processing
        start_index = 0
        if resume_from is not None:
            if resume_from <= 0:
                # Find first unprocessed author
                for i, (name, author_ids) in enumerate(authors_data):
                    primary_id = author_ids[0] if author_ids else "unknown"
                    filename = os.path.join(output_dir, f"{name.replace(' ', '_')}_{primary_id}.json")
                    if not os.path.exists(filename):
                        start_index = i
                        break
                else:
                    start_index = len(authors_data)  # All processed
                print(f"Auto-resuming from author #{start_index + 1}")
            else:
                start_index = resume_from - 1
                print(f"Resuming from author #{resume_from}")
        
        successful_fetches = 0
        failed_fetches = []
        batch_data = []
        total_processed = 0
        
        # Step 2: Fetch metadata for each author starting from start_index
        for i, (name, author_ids) in enumerate(authors_data[start_index:], start_index + 1):
            try:
                print(f"  Processing {name} (IDs: {author_ids}) [Author {i}/{len(authors_data)}]")
                
                # Check if already processed
                primary_id = author_ids[0] if author_ids else "unknown"
                filename = os.path.join(output_dir, f"{name.replace(' ', '_')}_{primary_id}.json")
                if os.path.exists(filename):
                    print(f"  Already processed, skipping...")
                    total_processed += 1
                    continue
                
                # Try to fetch metadata for each author ID (in case of multiple IDs)
                metadata = None
                for author_id in author_ids:
                    data = self.fetch_author_metadata(author_id)
                    if data:
                        metadata = data
                        print(f"  ✓ Successfully fetched metadata for {name} using ID {author_id}")
                        break
                
                if not metadata:
                    print(f"  ✗ Failed to fetch metadata for {name}")
                    failed_fetches.append((name, author_ids))
                    total_processed += 1
                    continue
                
                print(f"  Metadata: papers={metadata.get('paperCount', 0)}, citations={metadata.get('citationCount', 0)}, h-index={metadata.get('hIndex', 0)}")
                
                # Store batch data for saving
                batch_data.append((name, author_ids, metadata))
                successful_fetches += 1
                total_processed += 1
                
                # Respect rate limits
                time.sleep(0.2)  # 200ms delay between requests
                
            except Exception as e:
                print(f"  Error processing {name}: {e}")
                failed_fetches.append((name, author_ids))
                total_processed += 1
        
        # Step 3: Save all metadata
        print("Saving author metadata...")
        saved_files = []
        for name, author_ids, metadata in batch_data:
            try:
                filename = self.save_metadata(name, author_ids, metadata, output_dir)
                saved_files.append(filename)
                print(f"  Saved: {os.path.basename(filename)}")
            except Exception as e:
                print(f"  Error saving metadata for {name}: {e}")
        
        # Step 4: Summary
        print(f"\n{cohort_name} Cohort Summary:")
        print(f"- Total authors: {len(authors_data)}")
        print(f"- Authors processed this run: {total_processed}")
        print(f"- Successfully processed: {successful_fetches}/{total_processed}")
        print(f"- Failed to process: {len(failed_fetches)}")
        print(f"- Metadata files saved: {len(saved_files)}")
        
        if failed_fetches:
            print(f"- Failed authors: {', '.join([f[0] for f in failed_fetches])}")
        
        return {
            'cohort_name': cohort_name,
            'total_authors': len(authors_data),
            'total_processed': total_processed,
            'successful_fetches': successful_fetches,
            'failed_fetches': len(failed_fetches),
            'saved_files': len(saved_files),
            'failed_author_names': [f[0] for f in failed_fetches]
        }


def main():
    """
    Main function to fetch metadata for all cohorts
    """
    print("Starting Phase 1: Author Metadata Retrieval from cohort markdown files...")
    
    # Load configuration
    try:
        config = get_config()
        print("Configuration loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load configuration: {e}")
        # Use default paths
        config = type('Config', (), {
            'RAW_DATA_PATH': 'data/raw',
            'DATA_PATHS': {
                'raw': 'data/raw',
                'processed': 'data/processed',
                'interim': 'data/interim'
            }
        })()
    
    # Define cohort configurations using current repository structure
    cohorts = [
        {
            'name': '2006Cohert',
            'input_file': os.path.join(config.DATA_PATHS['raw'], 'config', 'Namelist', '2006Cohert.md'),
            'output_dir': os.path.join(config.DATA_PATHS['raw'], 's2', 'AuthorInfo')
        },
        {
            'name': '2016Cohert', 
            'input_file': os.path.join(config.DATA_PATHS['raw'], 'config', 'Namelist', '2016Cohert.md'),
            'output_dir': os.path.join(config.DATA_PATHS['raw'], 's2', 'AuthorInfo')
        },
        {
            'name': 'PresentCohert',
            'input_file': os.path.join(config.DATA_PATHS['raw'], 'config', 'Namelist', 'PresentCohert.md'), 
            'output_dir': os.path.join(config.DATA_PATHS['raw'], 's2', 'AuthorInfo')
        }
    ]
    
    # Initialize retriever
    retriever = MetadataRetriever()
    
    # Process each cohort
    all_results = []
    for cohort in cohorts:
        # Check if input file exists
        if not os.path.exists(cohort['input_file']):
            print(f"Warning: Input file {cohort['input_file']} not found, skipping...")
            continue
            
        try:
            result = retriever.process_cohort(
                cohort['name'], 
                cohort['input_file'], 
                cohort['output_dir']
            )
            all_results.append(result)
        except Exception as e:
            print(f"Error processing {cohort['name']}: {e}")
            continue
    
    # Overall summary
    print(f"\n" + "="*60)
    print("PHASE 1: METADATA RETRIEVAL SUMMARY")
    print("="*60)
    
    total_authors = sum(r['total_authors'] for r in all_results)
    total_successful = sum(r['successful_fetches'] for r in all_results)
    total_failed = sum(r['failed_fetches'] for r in all_results)
    total_files = sum(r['saved_files'] for r in all_results)
    
    print(f"Total cohorts processed: {len(all_results)}")
    print(f"Total authors found: {total_authors}")
    print(f"Total successful fetches: {total_successful}")
    print(f"Total failed fetches: {total_failed}")
    print(f"Total metadata files saved: {total_files}")
    
    if total_authors > 0:
        success_rate = (total_successful / total_authors) * 100
        print(f"Overall success rate: {success_rate:.1f}%")
    
    # Save summary to file
    summary_file = os.path.join(config.DATA_PATHS['raw'], 'metadata_summary.json')
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump({
            'phase': 'Phase 1 - Metadata Retrieval',
            'collection_date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_cohorts': len(all_results),
            'overall_stats': {
                'total_authors': total_authors,
                'successful_fetches': total_successful,
                'failed_fetches': total_failed,
                'success_rate': (total_successful / total_authors * 100) if total_authors > 0 else 0
            },
            'cohort_results': all_results
        }, f, indent=2)
    
    print(f"\nPhase 1 summary saved to: {summary_file}")
    print("Phase 1: Metadata retrieval completed!")


if __name__ == "__main__":
    main()