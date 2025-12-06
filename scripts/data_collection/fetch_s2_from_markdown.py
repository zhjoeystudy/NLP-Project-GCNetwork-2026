#!/usr/bin/env python3
"""
Semantic Scholar Data Retrieval Script
Fetches author data from namelist markdown files and saves to organized directories.
"""

import os
import sys
import re
import json
import time
import requests
from urllib.parse import urlparse
from typing import List, Tuple, Dict, Optional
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


class SemanticScholarRetriever:
    def __init__(self, base_url="https://api.semanticscholar.org/graph/v1/"):
        self.base_url = base_url
        self.session = self._create_retry_session()
        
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
    
    def fetch_author_details(self, author_id: str, max_papers: int = 500) -> Dict:
        """
        Fetch detailed author information and papers from Semantic Scholar
        """
        try:
            # Get author details with papers using direct author ID
            fields = "name,affiliations,papers.title,papers.abstract,papers.authors,papers.year,papers.citationCount,papers.externalIds,papers.paperId"
            author_url = f"{self.base_url}author/{author_id}?fields={fields}"
            
            response = self.session.get(author_url, timeout=30)
            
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
    
    def save_author_data(self, name: str, author_ids: List[str], author_data: Dict, output_dir: str):
        """
        Save author data to JSON file using primary author ID
        """
        os.makedirs(output_dir, exist_ok=True)
        primary_id = author_ids[0] if author_ids else "unknown"
        filename = os.path.join(output_dir, f"{name.replace(' ', '_')}_{primary_id}.json")
        
        # Write to JSON file
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "name": name,
                "author_ids": author_ids,
                "author_data": author_data
            }, f, indent=2, ensure_ascii=False)
        
        return filename
    
    def process_cohort(self, cohort_name: str, input_file: str, output_dir: str):
        """
        Process a single cohort file
        """
        print(f"\n=== Processing {cohort_name} Cohort ===")
        print(f"Input file: {input_file}")
        print(f"Output directory: {output_dir}")
        
        # Step 1: Parse author IDs from markdown file
        print("Parsing author IDs from markdown file...")
        authors_data = self.extract_author_ids_from_markdown(input_file)
        print(f"Found {len(authors_data)} authors in the file")
        
        successful_fetches = 0
        failed_fetches = []
        batch_data = []
        
        # Step 2: Fetch data for each author
        for name, author_ids in tqdm(authors_data, desc=f"Processing {cohort_name} authors"):
            try:
                print(f"  Processing {name} (IDs: {author_ids})")
                
                # Try to fetch data for each author ID (in case of multiple IDs)
                author_data = None
                for author_id in author_ids:
                    data = self.fetch_author_details(author_id)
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
                time.sleep(0.2)  # 200ms delay between requests
                
            except Exception as e:
                print(f"  Error processing {name}: {e}")
                failed_fetches.append((name, author_ids))
        
        # Step 3: Save all data
        print("Saving author data...")
        saved_files = []
        for name, author_ids, author_data in batch_data:
            try:
                filename = self.save_author_data(name, author_ids, author_data, output_dir)
                saved_files.append(filename)
                print(f"  Saved: {os.path.basename(filename)}")
            except Exception as e:
                print(f"  Error saving data for {name}: {e}")
        
        # Step 4: Summary
        print(f"\n{cohort_name} Cohort Summary:")
        print(f"- Successfully processed: {successful_fetches}/{len(authors_data)} authors")
        print(f"- Failed to process: {len(failed_fetches)} authors")
        print(f"- Data files saved: {len(saved_files)}")
        
        if failed_fetches:
            print(f"- Failed authors: {', '.join([f[0] for f in failed_fetches])}")
        
        return {
            'cohort_name': cohort_name,
            'total_authors': len(authors_data),
            'successful_fetches': successful_fetches,
            'failed_fetches': len(failed_fetches),
            'saved_files': len(saved_files),
            'failed_author_names': [f[0] for f in failed_fetches]
        }


def main():
    """
    Main function to fetch data for all cohorts
    """
    print("Starting Semantic Scholar data ingestion from cohort markdown files...")
    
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
    
    # Define cohort configurations using new directory structure
    cohorts = [
        {
            'name': '2006Cohert',
            'input_file': os.path.join(config.DATA_PATHS['raw'], 'config', '2006Cohert.md'),
            'output_dir': os.path.join(config.DATA_PATHS['raw'], 's2', '2006Cohert')
        },
        {
            'name': '2016Cohert', 
            'input_file': os.path.join(config.DATA_PATHS['raw'], 'config', '2016Cohert.md'),
            'output_dir': os.path.join(config.DATA_PATHS['raw'], 's2', '2016Cohert')
        },
        {
            'name': 'PresentCohert',
            'input_file': os.path.join(config.DATA_PATHS['raw'], 'config', 'PresentCohert.md'), 
            'output_dir': os.path.join(config.DATA_PATHS['raw'], 's2', 'PresentCohert')
        }
    ]
    
    # Initialize retriever
    retriever = SemanticScholarRetriever()
    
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
    print("OVERALL COLLECTION SUMMARY")
    print("="*60)
    
    total_authors = sum(r['total_authors'] for r in all_results)
    total_successful = sum(r['successful_fetches'] for r in all_results)
    total_failed = sum(r['failed_fetches'] for r in all_results)
    total_files = sum(r['saved_files'] for r in all_results)
    
    print(f"Total cohorts processed: {len(all_results)}")
    print(f"Total authors found: {total_authors}")
    print(f"Total successful fetches: {total_successful}")
    print(f"Total failed fetches: {total_failed}")
    print(f"Total data files saved: {total_files}")
    
    if total_authors > 0:
        success_rate = (total_successful / total_authors) * 100
        print(f"Overall success rate: {success_rate:.1f}%")
    
    # Save summary to file
    summary_file = os.path.join(config.DATA_PATHS['raw'], 'collection_summary.json')
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump({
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
    
    print(f"\nCollection summary saved to: {summary_file}")
    print("Data retrieval completed!")


if __name__ == "__main__":
    main()