"""
Quick demo script that doesn't require large models
Tests the core functionality without heavy computation
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.sequence_utils import (
    validate_sequence,
    clean_sequence,
    calculate_sequence_properties,
    extract_kmers
)

def main():
    print("="*60)
    print("Protein Function Prediction - Quick Demo")
    print("="*60)
    print()
    
    # Test sequence
    test_sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
    
    print("Test Sequence:")
    print(test_sequence[:60] + "..." if len(test_sequence) > 60 else test_sequence)
    print()
    
    # Validate
    print("1. Validating sequence...")
    is_valid = validate_sequence(test_sequence)
    print(f"   Valid: {is_valid}")
    print()
    
    # Clean
    print("2. Cleaning sequence...")
    cleaned = clean_sequence(test_sequence)
    print(f"   Length after cleaning: {len(cleaned)}")
    print()
    
    # Properties
    print("3. Calculating physicochemical properties...")
    props = calculate_sequence_properties(test_sequence)
    print(f"   Length: {props['length']}")
    print(f"   Molecular Weight: {props['molecular_weight']:.2f} Da")
    print(f"   Isoelectric Point: {props['isoelectric_point']:.2f}")
    print(f"   Aromaticity: {props['aromaticity']:.3f}")
    print(f"   Instability Index: {props['instability_index']:.2f}")
    print(f"   Gravy (Hydrophobicity): {props['gravy']:.3f}")
    print()
    
    # K-mers
    print("4. Extracting k-mers (k=3)...")
    kmers = extract_kmers(test_sequence, k=3)
    print(f"   Total unique 3-mers: {len(kmers)}")
    print(f"   Top 5 most frequent:")
    sorted_kmers = sorted(kmers.items(), key=lambda x: x[1], reverse=True)[:5]
    for kmer, count in sorted_kmers:
        print(f"      {kmer}: {count}")
    print()
    
    print("="*60)
    print("Demo completed successfully!")
    print()
    print("Next steps:")
    print("1. Increase Windows virtual memory to use full ESM2 model")
    print("2. Or use lightweight config: configs/lightweight_config.yaml")
    print("3. Run API: python -m src.inference_api")
    print("4. Run UI: streamlit run ui/streamlit_app.py")
    print("="*60)

if __name__ == '__main__':
    main()
