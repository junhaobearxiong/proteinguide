#!/usr/bin/env python3
"""
Create CATH code to ESM3 function keyword mapping
This scripts only uses natural language descriptors of each CATH code and
directly try to do string matching with ESM3 acceptable keywords, rather than
going through InterPro tags as in `create_cath_interpro_mapping.py`

This script:
1. Loads all CATH codes and names from cath-b-newest-names
2. Gets the complete ESM3 function keyword vocabulary  
3. Creates mappings using exact matching only
4. Tests on representative CATH codes
5. Caches the mapping for future use
"""

import os
import sys
import json
import re
import logging
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import torch
from esm.models.esm3 import ESM3
from huggingface_hub import login
from pdg.fold_class.utils.globals import data_dir

# Try to load ESM login token
try:
    from pdg.fold_class.utils.globals import ESM_LOGIN_TOKEN
    os.environ["HF_TOKEN"] = ESM_LOGIN_TOKEN
except ImportError:
    pass

def load_esm3_vocabulary():
    """Load the complete ESM3 function keyword vocabulary"""
    logging.info("Loading ESM3 model to get function vocabulary...")
    esm_token = os.getenv("HF_TOKEN")
    if esm_token:
        login(token=esm_token)
    
    model = ESM3.from_pretrained("esm3_sm_open_v1", device=torch.device("cpu"))
    function_tokenizer = model.tokenizers.function
    vocab = set(function_tokenizer.keyword_vocabulary)
    logging.info(f"Loaded {len(vocab)} function keywords from ESM3")
    return vocab

def load_cath_mapping():
    """Load CATH code to name mapping"""
    cath_file = data_dir / "cath-b-newest-names"
    cath_mapping = {}
    
    with open(cath_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(' ', 1)
            if len(parts) == 2:
                cath_code = parts[0]
                name = parts[1]
                cath_mapping[cath_code] = name
    
    logging.info(f"Loaded {len(cath_mapping)} CATH codes")
    return cath_mapping

def preprocess_text(text):
    """Preprocess text for matching (lowercase, remove special chars)"""
    text = text.lower()
    text = re.sub(r'[^\w\s\-_]', ' ', text)
    words = text.split()
    return words

def exact_full_string_match(cath_name, esm3_vocab):
    """Find exact match of full CATH name in ESM3 vocabulary"""
    processed_name = cath_name.lower().strip()
    if processed_name in esm3_vocab:
        return [processed_name]
    return []

def exact_word_matches(cath_name, esm3_vocab):
    """Find exact word matches between CATH name and ESM3 vocabulary"""
    cath_words = preprocess_text(cath_name)
    matches = []
    
    # Prioritize structural terms
    structural_terms = {'alpha', 'beta', 'barrel', 'bundle', 'helix', 'sheet', 'fold', 'domain'}
    
    for word in cath_words:
        if word in esm3_vocab and word in structural_terms:
            matches.append(word)
    
    # Then add other exact matches
    for word in cath_words:
        if word in esm3_vocab and word not in structural_terms and word not in matches:
            matches.append(word)
    
    return matches

def get_cath_class_keyword(cath_code):
    """Get deterministic structural keyword based on CATH C-level class"""
    if cath_code.startswith("1"):  # Mainly Alpha
        return "alpha"
    elif cath_code.startswith("2"):  # Mainly Beta
        return "beta"
    elif cath_code.startswith("3"):  # Alpha Beta
        return "alphabeta"
    else:  # Other classes (4+) - skip
        return None

def get_keywords_for_cath(cath_code, cath_name, esm3_vocab):
    """Get all relevant ESM3 keywords for a CATH code using exact matching strategies only"""
    
    all_keywords = set()
    
    # Include CATH class keyword (only for classes 1, 2, 3)
    class_keyword = get_cath_class_keyword(cath_code)
    # For C level class, no need to find other keywords
    if len(cath_code.split(".")) == 1:
        return [class_keyword]  
    
    # For A and T level class, always include the C level keyword
    if class_keyword:
        all_keywords.add(class_keyword)
       
    # Priority 1: Exact full string match (e.g., "orthogonal bundle")
    full_match = exact_full_string_match(cath_name, esm3_vocab)
    all_keywords.update(full_match)
    
    # Priority 2: Exact word matches, prioritizing structural terms
    word_matches = exact_word_matches(cath_name, esm3_vocab)
    all_keywords.update(word_matches)
    
    # Convert to sorted list for consistency
    return sorted(list(all_keywords))

def create_comprehensive_mapping(cath_mapping, esm3_vocab):
    """Create comprehensive CATH to ESM3 keyword mapping"""
    logging.info("Creating comprehensive CATH to ESM3 mapping...")
    
    cath_to_keywords = {}
    
    for cath_code, cath_name in tqdm(cath_mapping.items(), desc="Creating comprehensive CATH to ESM3 mapping"):
        keywords = get_keywords_for_cath(cath_code, cath_name, esm3_vocab)
        if keywords:  # Only include if we found at least one keyword
            cath_to_keywords[cath_code] = keywords
            logging.info(f"Mapped {cath_code} '{cath_name}' -> {keywords}")
        else:
            logging.info(f"Skipped {cath_code} '{cath_name}' (no valid keywords)")
    
    logging.info(f"Created mapping for {len(cath_to_keywords)} CATH codes")
    return cath_to_keywords

def test_representative_codes(cath_to_keywords, cath_mapping, esm3_vocab):
    """Test the mapping on representative CATH codes"""
    test_codes = ["2.40", "3.40", "3.40.190", "2.30.110"]
    
    logging.info("\n" + "="*80)
    logging.info("TESTING REPRESENTATIVE CATH CODES")
    logging.info("="*80)
    
    for cath_code in test_codes:
        logging.info(f"\nCATH Code: {cath_code}")
        
        if cath_code in cath_mapping:
            cath_name = cath_mapping[cath_code]
            logging.info(f"Name: {cath_name}")
            
            if cath_code in cath_to_keywords:
                keywords = cath_to_keywords[cath_code]
                logging.info(f"ESM3 Keywords: {keywords}")
                
                # Show detailed breakdown of matching process
                logging.info("  Matching Process:")
                
                # Check what matched
                full_match = exact_full_string_match(cath_name, esm3_vocab)
                if full_match:
                    logging.info(f"    ✓ Full string match: {full_match}")
                
                word_matches = exact_word_matches(cath_name, esm3_vocab) 
                if word_matches:
                    logging.info(f"    ✓ Word matches: {word_matches}")
                
                class_keyword = get_cath_class_keyword(cath_code)
                if class_keyword:
                    logging.info(f"    ✓ CATH class keyword: '{class_keyword}'")
            else:
                logging.info("No keywords found!")
        else:
            logging.info("CATH code not found in mapping!")
        
        logging.info("-" * 40)

def save_mapping(cath_to_keywords, cath_mapping, output_dir):
    """Save the mapping to JSON file for inspection and use"""
    
    # Create detailed mapping for JSON (human-readable)
    detailed_mapping = {}
    for cath_code, keywords in cath_to_keywords.items():
        cath_name = cath_mapping.get(cath_code, "Unknown")
        detailed_mapping[cath_code] = {
            "cath_name": cath_name,
            "esm3_keywords": keywords  # Now a list instead of single keyword
        }
    
    # Save as JSON for manual inspection and programmatic use
    json_file = output_dir / "cath_to_esm3_mapping.json"
    with open(json_file, 'w') as f:
        json.dump(detailed_mapping, f, indent=2, sort_keys=True)
    logging.info(f"Mapping saved to: {json_file}")
    
    return json_file

def load_cath_code_to_name_mapping(cath_names_file_path: str) -> dict[str, str]:
    """Load CATH code to name mapping from the cath-b-newest-names file"""
    cath_mapping = {}
    
    with open(cath_names_file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(' ', 1)
            if len(parts) == 2:
                cath_code = parts[0]
                name = parts[1]
                cath_mapping[cath_code] = name
    
    return cath_mapping

def load_cached_cath_to_esm3_mapping(mapping_file: str = None) -> dict:
    """Load the cached CATH code to ESM3 keyword mapping from JSON file."""
    import json
    from pathlib import Path
    from pdg.fold_class.utils.globals import data_dir
    
    if mapping_file is None:
        mapping_file = data_dir / "cath_to_esm3_mapping.json"
    
    if not Path(mapping_file).exists():
        raise FileNotFoundError(f"CATH to ESM3 mapping file not found: {mapping_file}")
    
    with open(mapping_file, 'r') as f:
        detailed_mapping = json.load(f)
    
    # Extract just the CATH code -> ESM3 keywords mapping
    cath_to_keywords = {}
    for cath_code, info in detailed_mapping.items():
        cath_to_keywords[cath_code] = info["esm3_keywords"]
    
    return cath_to_keywords

def map_cath_code_to_function_annotation(cath_code: str, cath_names_mapping: dict[str, str] = None,
                                       cached_mapping: dict = None) -> list[str]:
    """Map CATH code to ESM3-compatible function annotation keywords"""
    # If cached mapping is provided and contains the code, use it
    if cached_mapping and cath_code in cached_mapping:
        return cached_mapping[cath_code]
    
    # Fallback to simple C-level mapping (only for classes 1, 2, 3)
    class_keyword = get_cath_class_keyword(cath_code)
    if class_keyword:
        return [class_keyword]
    else:
        # For class 4+ or unknown, return empty list
        return []

def main():
    # Load data
    esm3_vocab = load_esm3_vocabulary()
    cath_mapping = load_cath_mapping()
    
    # Create comprehensive mapping
    cath_to_keywords = create_comprehensive_mapping(cath_mapping, esm3_vocab)
    
    # Test on representative codes
    test_representative_codes(cath_to_keywords, cath_mapping, esm3_vocab)
    
    # Save mapping to data directory
    data_dir.mkdir(exist_ok=True)
    json_file = save_mapping(cath_to_keywords, cath_mapping, data_dir)
    
    # Statistics
    logging.info(f"\n" + "="*80)
    logging.info("MAPPING STATISTICS")
    logging.info("="*80)
    
    # Count keyword frequency
    keyword_freq = {}
    total_keywords = 0
    for keywords in cath_to_keywords.values():
        total_keywords += len(keywords)
        for keyword in keywords:
            keyword_freq[keyword] = keyword_freq.get(keyword, 0) + 1
    
    logging.info(f"Total CATH codes mapped: {len(cath_to_keywords)}")
    logging.info(f"Total keywords assigned: {total_keywords}")
    if cath_to_keywords:
        logging.info(f"Average keywords per CATH code: {total_keywords / len(cath_to_keywords):.2f}")
    logging.info(f"Unique keywords used: {len(keyword_freq)}")
    
    # Show most common keywords
    top_keywords = sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)[:10]
    logging.info(f"\nTop 10 most used keywords:")
    for keyword, count in top_keywords:
        logging.info(f"  '{keyword}': {count} CATH codes")
    
    # Show some examples of different matching types
    logging.info(f"\nExample mappings:")
    example_codes = ["1.10", "2.40", "3.40", "2.30.110"]
    for code in example_codes:
        if code in cath_to_keywords and code in cath_mapping:
            name = cath_mapping[code]
            keywords = cath_to_keywords[code]
            logging.info(f"  {code} '{name}' -> {keywords}")

if __name__ == "__main__":
    main()