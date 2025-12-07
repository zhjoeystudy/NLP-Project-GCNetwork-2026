#!/usr/bin/env python3
"""
Update GraphML network with author metadata from Semantic Scholar.
Parses all author metadata files and adds them as node attributes to the network.
"""

import json
import os
import glob
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import Dict, List, Any
import time


def parse_author_metadata(metadata_dir: str) -> Dict[str, Dict]:
    """
    Parse all JSON metadata files in the AuthorInfo directory.
    
    Args:
        metadata_dir: Path to the AuthorInfo directory containing JSON files
        
    Returns:
        Dictionary mapping author names to their metadata
    """
    print(f"Parsing author metadata from: {metadata_dir}")
    
    # Find all JSON files
    json_files = glob.glob(os.path.join(metadata_dir, "*.json"))
    print(f"Found {len(json_files)} metadata files")
    
    author_metadata = {}
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract metadata
            name = data.get('name', '')
            author_ids = data.get('author_ids', [])
            metadata = data.get('metadata', {})
            
            # Create comprehensive metadata entry
            metadata_entry = {
                'name': name,
                'author_ids': author_ids,
                'semantic_scholar_id': metadata.get('authorId', ''),
                'display_name': metadata.get('name', name),
                'affiliations': metadata.get('affiliations', []),
                'homepage': metadata.get('homepage'),
                'paper_count': metadata.get('paperCount', 0),
                'citation_count': metadata.get('citationCount', 0),
                'h_index': metadata.get('hIndex', 0),
                'first_paper_year': metadata.get('first_paper_year'),
                'last_paper_year': metadata.get('last_paper_year'),
                'academic_age': metadata.get('academic_age', 0),
                'external_ids': metadata.get('externalIds', {})
            }
            
            author_metadata[name] = metadata_entry
            print(f"  ✓ Parsed: {name} (Papers: {metadata_entry['paper_count']}, Citations: {metadata_entry['citation_count']})")
            
        except Exception as e:
            print(f"  ✗ Error parsing {json_file}: {e}")
    
    print(f"Successfully parsed {len(author_metadata)} author metadata entries")
    return author_metadata


def load_authors_mapping(authors_map_file: str) -> Dict[str, str]:
    """
    Load the authors mapping from JSON file.
    
    Args:
        authors_map_file: Path to the authors_map.json file
        
    Returns:
        Dictionary mapping S2 IDs to author names
    """
    try:
        with open(authors_map_file, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        print(f"Loaded authors mapping with {len(mapping)} entries")
        return mapping
    except Exception as e:
        print(f"Error loading authors mapping: {e}")
        return {}


def add_graphml_node_attributes(graphml_file: str, author_metadata: Dict[str, Dict], 
                               authors_mapping: Dict[str, str]) -> None:
    """
    Add author metadata as node attributes to the GraphML file.
    
    Args:
        graphml_file: Path to the GraphML file to update
        author_metadata: Dictionary of author metadata
        authors_mapping: Dictionary mapping S2 IDs to author names
    """
    print(f"Updating GraphML file: {graphml_file}")
    
    # Parse the GraphML file
    tree = ET.parse(graphml_file)
    root = tree.getroot()
    
    # Define namespace
    ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}
    
    # Find the graph element
    graph = root.find('.//graphml:graph', ns)
    if graph is None:
        print("Error: Could not find graph element in GraphML file")
        return
    
    # Add new node attributes (keys)
    keys_to_add = [
        ('paper_count', 'node', 'int'),
        ('citation_count', 'node', 'int'),
        ('h_index', 'node', 'int'),
        ('academic_age', 'node', 'int'),
        ('first_paper_year', 'node', 'int'),
        ('last_paper_year', 'node', 'int'),
        ('semantic_scholar_id', 'node', 'string'),
        ('display_name', 'node', 'string'),
        ('homepage', 'node', 'string'),
        ('external_ids', 'node', 'string')
    ]
    
    # Find existing keys to avoid duplicates
    existing_keys = set()
    for key in root.findall('.//graphml:key', ns):
        existing_keys.add(key.get('attr.name'))
    
    # Add new keys if they don't exist
    key_id_map = {}
    for attr_name, for_type, attr_type in keys_to_add:
        if attr_name not in existing_keys:
            key_id = f"d{len(existing_keys) + len(key_id_map)}"
            key_element = ET.Element(f"{{{ns['graphml']}}}key")
            key_element.set('id', key_id)
            key_element.set('for', for_type)
            key_element.set('attr.name', attr_name)
            key_element.set('attr.type', attr_type)
            
            # Insert as the first element
            root.insert(0, key_element)
            
            key_id_map[attr_name] = key_id
            print(f"  Added key: {attr_name} (id: {key_id})")
        else:
            # Find existing key id
            for key in root.findall('.//graphml:key[@attr.name="' + attr_name + '"]', ns):
                key_id_map[attr_name] = key.get('id')
                break
    
    # Create mapping from S2 IDs to author names for easier lookup
    s2_to_author = {}
    for s2_id, author_name in authors_mapping.items():
        s2_to_author[s2_id] = author_name
    
    # Add metadata to nodes
    nodes_updated = 0
    nodes_with_metadata = 0
    
    for node in graph.findall('.//graphml:node', ns):
        node_id = node.get('id')
        
        # Try to find metadata for this author
        metadata = None
        
        # Method 1: Direct name match
        if node_id in author_metadata:
            metadata = author_metadata[node_id]
        
        # Method 2: Find by S2 ID in metadata
        if metadata is None:
            # Look through metadata to find matching S2 ID
            for author_name, author_data in author_metadata.items():
                s2_id = author_data.get('semantic_scholar_id', '')
                if s2_id in s2_to_author and s2_to_author[s2_id] == node_id:
                    metadata = author_data
                    break
        
        # Method 3: Check if any S2 ID in author_data matches
        if metadata is None:
            for author_name, author_data in author_metadata.items():
                if author_data.get('semantic_scholar_id', '') in authors_mapping:
                    mapped_name = authors_mapping.get(author_data.get('semantic_scholar_id', ''))
                    if mapped_name == node_id:
                        metadata = author_data
                        break
        
        if metadata:
            nodes_with_metadata += 1
            
            # Add data elements to the node
            data_elements = {
                'paper_count': str(metadata.get('paper_count', 0)),
                'citation_count': str(metadata.get('citation_count', 0)),
                'h_index': str(metadata.get('h_index', 0)),
                'academic_age': str(metadata.get('academic_age', 0)),
                'first_paper_year': str(metadata.get('first_paper_year', '')),
                'last_paper_year': str(metadata.get('last_paper_year', '')),
                'semantic_scholar_id': metadata.get('semantic_scholar_id', ''),
                'display_name': metadata.get('display_name', node_id),
                'homepage': metadata.get('homepage', ''),
                'external_ids': json.dumps(metadata.get('external_ids', {}))
            }
            
            # Remove existing data elements for these attributes
            data_elements_to_remove = []
            for data_elem in node.findall('.//graphml:data', ns):
                attr_key = data_elem.get('key')
                if attr_key in key_id_map.values():
                    data_elements_to_remove.append(data_elem)
            
            for data_elem in data_elements_to_remove:
                node.remove(data_elem)
            
            # Add new data elements
            for attr_name, value in data_elements.items():
                if attr_name in key_id_map:
                    data_element = ET.Element(f"{{{ns['graphml']}}}data")
                    data_element.set('key', key_id_map[attr_name])
                    data_element.text = value
                    node.append(data_element)
            
            nodes_updated += 1
            if nodes_updated <= 5:  # Show details for first few nodes
                print(f"  ✓ Updated node: {node_id}")
                print(f"    Papers: {metadata.get('paper_count', 0)}, Citations: {metadata.get('citation_count', 0)}, H-index: {metadata.get('h_index', 0)}")
        else:
            print(f"  - No metadata found for: {node_id}")
    
    print(f"\nGraphML update summary:")
    print(f"  Total nodes: {len(graph.findall('.//graphml:node', ns))}")
    print(f"  Nodes with metadata: {nodes_with_metadata}")
    print(f"  Nodes updated: {nodes_updated}")
    
    # Save the updated GraphML file
    # Pretty print the XML
    rough_string = ET.tostring(root, 'unicode')
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ", encoding='utf-8')
    
    with open(graphml_file, 'wb') as f:
        f.write(pretty_xml)
    
    print(f"Updated GraphML file saved: {graphml_file}")


def save_metadata_summary(author_metadata: Dict[str, Dict], output_file: str) -> None:
    """
    Save a summary of all author metadata to a JSON file.
    
    Args:
        author_metadata: Dictionary of author metadata
        output_file: Path to save the summary JSON file
    """
    print(f"Saving metadata summary to: {output_file}")
    
    # Create summary statistics
    total_authors = len(author_metadata)
    total_papers = sum(m.get('paper_count', 0) for m in author_metadata.values())
    total_citations = sum(m.get('citation_count', 0) for m in author_metadata.values())
    
    # Academic age statistics
    academic_ages = [m.get('academic_age', 0) for m in author_metadata.values() if m.get('academic_age', 0) > 0]
    avg_academic_age = sum(academic_ages) / len(academic_ages) if academic_ages else 0
    
    summary = {
        'collection_date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_authors': total_authors,
        'total_papers': total_papers,
        'total_citations': total_citations,
        'average_papers_per_author': total_papers / total_authors if total_authors > 0 else 0,
        'average_citations_per_author': total_citations / total_authors if total_authors > 0 else 0,
        'average_academic_age': avg_academic_age,
        'authors_by_paper_count': sorted(
            [(m.get('name', name), m.get('paper_count', 0)) for name, m in author_metadata.items()],
            key=lambda x: x[1], reverse=True
        )[:10],
        'authors_by_citation_count': sorted(
            [(m.get('name', name), m.get('citation_count', 0)) for name, m in author_metadata.items()],
            key=lambda x: x[1], reverse=True
        )[:10],
        'authors_metadata': author_metadata
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"Metadata summary saved with {total_authors} authors")
    print(f"  Total papers: {total_papers:,}")
    print(f"  Total citations: {total_citations:,}")
    print(f"  Average academic age: {avg_academic_age:.1f} years")


def main():
    """
    Main function to update GraphML with author metadata.
    """
    print("=" * 60)
    print("UPDATING GRAPHML WITH AUTHOR METADATA")
    print("=" * 60)
    
    # Define paths
    base_dir = "d:/files/Undergraduate/FA25/ECE4440J/Project/ECE4440J-Project-GCNetwork-2025"
    metadata_dir = os.path.join(base_dir, "data", "raw", "s2", "AuthorInfo")
    graphml_file = os.path.join(base_dir, "data", "processed", "graphs", "faculty_network.graphml")
    authors_map_file = os.path.join(base_dir, "data", "processed", "graphs", "authors_map.json")
    summary_file = os.path.join(base_dir, "data", "processed", "authors_metadata_summary.json")
    
    # Check if files exist
    if not os.path.exists(metadata_dir):
        print(f"Error: Metadata directory not found: {metadata_dir}")
        return
    
    if not os.path.exists(graphml_file):
        print(f"Error: GraphML file not found: {graphml_file}")
        return
    
    # Step 1: Parse author metadata
    author_metadata = parse_author_metadata(metadata_dir)
    if not author_metadata:
        print("No author metadata found. Exiting.")
        return
    
    # Step 2: Load authors mapping
    authors_mapping = load_authors_mapping(authors_map_file)
    
    # Step 3: Save metadata summary
    save_metadata_summary(author_metadata, summary_file)
    
    # Step 4: Update GraphML with metadata
    add_graphml_node_attributes(graphml_file, author_metadata, authors_mapping)
    
    print("\n" + "=" * 60)
    print("GRAPHML UPDATE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"✓ Parsed metadata for {len(author_metadata)} authors")
    print(f"✓ Updated GraphML file with node attributes")
    print(f"✓ Saved metadata summary to: {summary_file}")


if __name__ == "__main__":
    main()