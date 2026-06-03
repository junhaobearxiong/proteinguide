#!/usr/bin/env python3
"""
Create and use CATH code to InterPro labels mapping.

This script:
1. Processes InterPro XML file to extract InterPro → CATH H-level mappings
2. Processes CATH hierarchy from cath-b-newest-names (A/T/H levels, filter 1/2/3 only)
3. Creates aggregated A/T-level → InterPro labels mappings
4. Provides utility functions to use the cached mappings

Output files:
- interpro_to_cath_h.json: InterPro ID → list of CATH H-level codes
- cath_hierarchy.json: CATH hierarchy structure (A→T→H mappings)
- cath_at_to_interpro.json: CATH A/T-level codes → list of InterPro labels
"""

import xml.etree.ElementTree as ET
import json
import re
from collections import defaultdict
from pathlib import Path
import sys
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_interpro_xml(xml_file_path):
    """
    Parse InterPro XML to extract InterPro → CATH H-level mappings.
    
    Args:
        xml_file_path (str): Path to interpro.xml file
        
    Returns:
        dict: {interpro_id: [list_of_cath_h_codes]}
    """
    logging.info("Parsing InterPro XML file...")
    
    interpro_to_cath = {}
    
    # Parse XML
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    
    processed_count = 0
    cathgene3d_count = 0
    
    # Find all interpro entries with type="Homologous_superfamily"
    for interpro in root.findall('interpro[@type="Homologous_superfamily"]'):
        interpro_id = interpro.get('id')
        processed_count += 1
        
        # Find member_list entries with CATHGENE3D database
        member_list = interpro.find('member_list')
        if member_list is not None:
            cath_codes = []
            
            for db_xref in member_list.findall('db_xref[@db="CATHGENE3D"]'):
                dbkey = db_xref.get('dbkey')
                if dbkey and dbkey.startswith('G3DSA:'):
                    # Strip G3DSA: prefix to get CATH code
                    cath_code = dbkey[6:]  # Remove 'G3DSA:'
                    
                    # Validate it's an H-level code (4 parts)
                    if len(cath_code.split('.')) == 4:
                        cath_codes.append(cath_code)
            
            if cath_codes:
                interpro_to_cath[interpro_id] = cath_codes
                cathgene3d_count += 1
        
        if processed_count % 1000 == 0:
            logging.info(f"Processed {processed_count} InterPro entries...")
    
    logging.info(f"Found {cathgene3d_count} InterPro entries with CATHGENE3D mappings out of {processed_count} total")
    logging.info(f"Total InterPro → CATH H-level mappings: {len(interpro_to_cath)}")
    
    return interpro_to_cath

def parse_cath_hierarchy(cath_names_file):
    """
    Parse CATH hierarchy from cath-b-newest-names file.
    
    Args:
        cath_names_file (str): Path to cath-b-newest-names file
        
    Returns:
        dict: Hierarchy structure with a_to_t, a_to_h, t_to_h mappings
    """
    logging.info("Parsing CATH hierarchy...")
    
    a_codes = set()  # 2-level codes (A level)
    t_codes = set()  # 3-level codes (T level)  
    h_codes = set()  # 4-level codes (H level)
    
    with open(cath_names_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Split on first space to separate code from description
            parts = line.split(' ', 1)
            if len(parts) < 2 or not parts[1].strip():
                # Skip entries with empty descriptions
                continue
                
            cath_code = parts[0]
            
            # Only process codes starting with 1, 2, or 3
            if not cath_code.startswith(('1.', '2.', '3.', '4.')):
                continue
            
            # Determine level by number of dots
            levels = cath_code.split('.')
            
            if len(levels) == 2:
                # A level (e.g., "1.10")
                a_codes.add(cath_code)
            elif len(levels) == 3:
                # T level (e.g., "1.10.8")
                t_codes.add(cath_code)
            elif len(levels) == 4:
                # H level (e.g., "1.10.8.10")
                h_codes.add(cath_code)
    
    logging.info(f"Found {len(a_codes)} A-level codes, {len(t_codes)} T-level codes, {len(h_codes)} H-level codes")
    
    # Build hierarchy mappings
    a_to_t = defaultdict(list)
    a_to_h = defaultdict(list)
    t_to_h = defaultdict(list)
    
    # Map T codes to their parent A codes
    for t_code in t_codes:
        a_code = '.'.join(t_code.split('.')[:2])  # First 2 parts
        if a_code in a_codes:
            a_to_t[a_code].append(t_code)
    
    # Map H codes to their parent A and T codes
    for h_code in h_codes:
        levels = h_code.split('.')
        a_code = '.'.join(levels[:2])  # First 2 parts
        t_code = '.'.join(levels[:3])  # First 3 parts
        
        if a_code in a_codes:
            a_to_h[a_code].append(h_code)
        if t_code in t_codes:
            t_to_h[t_code].append(h_code)
    
    # Sort the lists for consistency
    hierarchy = {
        'a_to_t': {k: sorted(v) for k, v in a_to_t.items()},
        'a_to_h': {k: sorted(v) for k, v in a_to_h.items()},
        't_to_h': {k: sorted(v) for k, v in t_to_h.items()}
    }
    
    logging.info(f"Built hierarchy: {len(hierarchy['a_to_t'])} A→T mappings, {len(hierarchy['a_to_h'])} A→H mappings, {len(hierarchy['t_to_h'])} T→H mappings")
    
    return hierarchy

def create_at_to_interpro_mapping(interpro_to_cath, hierarchy):
    """
    Create A/T-level to InterPro labels mapping.
    
    Args:
        interpro_to_cath (dict): InterPro → CATH H-level mappings
        hierarchy (dict): CATH hierarchy structure
        
    Returns:
        dict: {cath_code: [interpro_labels]}
    """
    logging.info("Creating A/T-level to InterPro mappings...")
    
    # Reverse mapping: H-level code → InterPro IDs
    h_to_interpro = defaultdict(list)
    for interpro_id, h_codes in interpro_to_cath.items():
        for h_code in h_codes:
            h_to_interpro[h_code].append(interpro_id)
    
    logging.info(f"Created reverse mapping for {len(h_to_interpro)} H-level codes")
    
    at_to_interpro = {}
    
    # Map A-level codes to InterPro labels
    for a_code, h_codes in hierarchy['a_to_h'].items():
        interpro_labels = set()
        for h_code in h_codes:
            if h_code in h_to_interpro:
                interpro_labels.update(h_to_interpro[h_code])
        
        if interpro_labels:
            at_to_interpro[a_code] = sorted(list(interpro_labels))
    
    # Map T-level codes to InterPro labels  
    for t_code, h_codes in hierarchy['t_to_h'].items():
        interpro_labels = set()
        for h_code in h_codes:
            if h_code in h_to_interpro:
                interpro_labels.update(h_to_interpro[h_code])
        
        if interpro_labels:
            at_to_interpro[t_code] = sorted(list(interpro_labels))
    
    logging.info(f"Created {len(at_to_interpro)} A/T-level to InterPro mappings")
    
    return at_to_interpro

def create_cath_interpro_mapping_files():
    """
    Create all the cached mapping files. This is the main function that recreates
    the mapping files we generated earlier.
    """
    # Define file paths
    from pdg.fold_class.utils.globals import data_dir
    data_dir_path = Path(data_dir) / "cath_to_esm3_keywords"
    
    interpro_xml_file = data_dir_path / "interpro.xml"
    cath_names_file = data_dir_path / "cath-b-newest-names"
    
    # Output files
    interpro_to_cath_file = data_dir_path / "interpro_to_cath_h.json"
    hierarchy_file = data_dir_path / "cath_hierarchy.json"
    at_to_interpro_file = data_dir_path / "cath_at_to_interpro.json"
    
    # Verify input files exist
    if not interpro_xml_file.exists():
        raise FileNotFoundError(f"InterPro XML file not found: {interpro_xml_file}")
    
    if not cath_names_file.exists():
        raise FileNotFoundError(f"CATH names file not found: {cath_names_file}")
    
    logging.info("Starting CATH to InterPro mapping creation...")
    
    # Step 1: Parse InterPro XML
    interpro_to_cath = parse_interpro_xml(interpro_xml_file)
    
    # Step 2: Parse CATH hierarchy
    hierarchy = parse_cath_hierarchy(cath_names_file)
    
    # Step 3: Create A/T-level to InterPro mapping
    at_to_interpro = create_at_to_interpro_mapping(interpro_to_cath, hierarchy)
    
    # Save output files
    logging.info("Saving output files...")
    
    with open(interpro_to_cath_file, 'w') as f:
        json.dump(interpro_to_cath, f, indent=2)
    logging.info(f"Saved: {interpro_to_cath_file}")
    
    with open(hierarchy_file, 'w') as f:
        json.dump(hierarchy, f, indent=2)
    logging.info(f"Saved: {hierarchy_file}")
    
    with open(at_to_interpro_file, 'w') as f:
        json.dump(at_to_interpro, f, indent=2)
    logging.info(f"Saved: {at_to_interpro_file}")
    
    logging.info("CATH to InterPro mapping creation completed successfully!")
    
    # Print some statistics
    logging.info("\nSummary:")
    logging.info(f"- InterPro entries with CATH mappings: {len(interpro_to_cath)}")
    logging.info(f"- A-level codes: {len([k for k in hierarchy['a_to_h'].keys()])}")
    logging.info(f"- T-level codes: {len([k for k in hierarchy['t_to_h'].keys()])}")
    logging.info(f"- A/T codes with InterPro mappings: {len(at_to_interpro)}")

# ============================================================================
# Utility functions to use the cached mappings
# ============================================================================

def load_cath_to_interpro_mapping() -> dict[str, list[str]]:
    """
    Load cached CATH A/T-level to InterPro labels mapping from JSON file.
    
    Returns:
        dict: {cath_code: [interpro_labels]}
    """
    from pdg.fold_class.utils.globals import data_dir
    
    mapping_file = Path(data_dir) / "cath_to_esm3_keywords" / "cath_at_to_interpro.json"
    
    if not mapping_file.exists():
        raise FileNotFoundError(f"CATH to InterPro mapping file not found: {mapping_file}")
    
    with open(mapping_file, 'r') as f:
        mapping = json.load(f)
    
    return mapping

def load_cath_hierarchy() -> dict:
    """
    Load cached CATH hierarchy structure from JSON file.
    
    Returns:
        dict: Hierarchy with a_to_t, a_to_h, t_to_h mappings
    """
    from pdg.fold_class.utils.globals import data_dir
    
    hierarchy_file = Path(data_dir) / "cath_to_esm3_keywords" / "cath_hierarchy.json"
    
    if not hierarchy_file.exists():
        raise FileNotFoundError(f"CATH hierarchy file not found: {hierarchy_file}")
    
    with open(hierarchy_file, 'r') as f:
        hierarchy = json.load(f)
    
    return hierarchy

def map_cath_code_to_interpro_labels(cath_code: str, cached_mapping: dict = None) -> list[str]:
    """
    Map CATH code to list of InterPro labels.
    
    This function only handles A and T level codes:
    - For A/T level codes: Direct lookup in cached mapping
    - For C/H level codes: Returns empty list
    
    Args:
        cath_code: CATH code (A or T level expected)
        cached_mapping: Optional pre-loaded mapping dict. If not provided, will load from file.
        
    Returns:
        List of InterPro labels (e.g., ["IPR001227", "IPR003374"])
        Returns empty list if no mapping found or for C/H level codes
    """
    # Load mapping if not provided
    if cached_mapping is None:
        try:
            cached_mapping = load_cath_to_interpro_mapping()
        except FileNotFoundError as e:
            logging.warning(f"Could not load cached mappings: {e}")
            return []
    
    # Determine CATH level by number of parts
    parts = cath_code.split('.')
    
    if len(parts) == 2:
        # A level (e.g., "2.40") - direct lookup
        return cached_mapping.get(cath_code, [])
    
    elif len(parts) == 3:
        # T level (e.g., "2.40.190") - direct lookup
        return cached_mapping.get(cath_code, [])
    
    else:
        # C level (1 part) or H level (4 parts) - return empty list
        return []

def get_all_interpro_labels_for_cath_codes(cath_codes: list[str]) -> list[str]:
    """
    Get all unique InterPro labels for a list of CATH codes.
    
    Args:
        cath_codes: List of CATH codes
        
    Returns:
        Sorted list of unique InterPro labels
    """
    all_labels = set()
    for cath_code in cath_codes:
        labels = map_cath_code_to_interpro_labels(cath_code)
        all_labels.update(labels)
    
    return sorted(list(all_labels))

def get_cath_codes_for_interpro_label(interpro_label: str) -> list[str]:
    """
    Get all CATH A/T-level codes associated with a specific InterPro label.
    
    Args:
        interpro_label: InterPro ID (e.g., "IPR001227")
        
    Returns:
        List of CATH codes that have this InterPro label
    """
    try:
        mapping = load_cath_to_interpro_mapping()
    except FileNotFoundError as e:
        logging.warning(f"Could not load cached mappings: {e}")
        return []
    
    cath_codes = []
    for cath_code, interpro_labels in mapping.items():
        if interpro_label in interpro_labels:
            cath_codes.append(cath_code)
    
    return sorted(cath_codes)

def main():
    """Main function to create the mapping files."""
    create_cath_interpro_mapping_files()

if __name__ == "__main__":
    main()
