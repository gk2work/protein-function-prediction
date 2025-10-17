"""Protein sequence utility functions"""

import re
from typing import Dict, List, Optional, Tuple
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis


# Standard amino acids
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
EXTENDED_AA = STANDARD_AA | set("XUBZO")  # Include ambiguous codes


def validate_sequence(sequence: str, allow_extended: bool = False) -> bool:
    """
    Validate if a string is a valid protein sequence
    
    Args:
        sequence: Amino acid sequence string
        allow_extended: Allow extended amino acid codes (X, U, B, Z, O)
    
    Returns:
        True if valid, False otherwise
    """
    if not sequence or not isinstance(sequence, str):
        return False
    
    sequence = sequence.upper().strip()
    allowed_chars = EXTENDED_AA if allow_extended else STANDARD_AA
    
    return all(aa in allowed_chars for aa in sequence)


def clean_sequence(sequence: str, remove_gaps: bool = True) -> str:
    """
    Clean and standardize protein sequence
    
    Args:
        sequence: Raw amino acid sequence
        remove_gaps: Remove gap characters (-, .)
    
    Returns:
        Cleaned sequence string
    """
    # Convert to uppercase
    sequence = sequence.upper().strip()
    
    # Remove whitespace
    sequence = re.sub(r'\s+', '', sequence)
    
    # Remove gaps if requested
    if remove_gaps:
        sequence = sequence.replace('-', '').replace('.', '')
    
    # Remove non-amino acid characters
    sequence = ''.join(aa for aa in sequence if aa in EXTENDED_AA)
    
    return sequence


def calculate_sequence_properties(sequence: str) -> Dict[str, float]:
    """
    Calculate physicochemical properties of a protein sequence
    
    Args:
        sequence: Amino acid sequence
    
    Returns:
        Dictionary of sequence properties
    """
    # Clean sequence first
    sequence = clean_sequence(sequence)
    
    if not sequence:
        return {}
    
    try:
        analyzer = ProteinAnalysis(sequence)
        
        properties = {
            'length': len(sequence),
            'molecular_weight': analyzer.molecular_weight(),
            'aromaticity': analyzer.aromaticity(),
            'instability_index': analyzer.instability_index(),
            'isoelectric_point': analyzer.isoelectric_point(),
            'gravy': analyzer.gravy(),  # Grand average of hydropathy
        }
        
        # Secondary structure fractions
        helix, turn, sheet = analyzer.secondary_structure_fraction()
        properties.update({
            'helix_fraction': helix,
            'turn_fraction': turn,
            'sheet_fraction': sheet
        })
        
        # Amino acid composition
        aa_composition = analyzer.get_amino_acids_percent()
        for aa, percent in aa_composition.items():
            properties[f'aa_{aa}_percent'] = percent
        
        # Charge at pH 7
        properties['charge_at_pH7'] = calculate_charge(sequence, pH=7.0)
        
        return properties
        
    except Exception as e:
        print(f"Error calculating properties: {e}")
        return {'length': len(sequence)}


def calculate_charge(sequence: str, pH: float = 7.0) -> float:
    """
    Calculate net charge of protein at given pH
    
    Args:
        sequence: Amino acid sequence
        pH: pH value
    
    Returns:
        Net charge
    """
    # pKa values for ionizable groups
    pKa = {
        'N_terminus': 9.69,
        'C_terminus': 2.34,
        'K': 10.53,  # Lysine
        'R': 12.48,  # Arginine
        'H': 6.00,   # Histidine
        'D': 3.65,   # Aspartic acid
        'E': 4.25,   # Glutamic acid
        'C': 8.18,   # Cysteine
        'Y': 10.07   # Tyrosine
    }
    
    charge = 0.0
    
    # N-terminus (positive)
    charge += 1 / (1 + 10 ** (pH - pKa['N_terminus']))
    
    # C-terminus (negative)
    charge -= 1 / (1 + 10 ** (pKa['C_terminus'] - pH))
    
    # Positive residues
    for aa in ['K', 'R', 'H']:
        count = sequence.count(aa)
        charge += count / (1 + 10 ** (pH - pKa[aa]))
    
    # Negative residues
    for aa in ['D', 'E']:
        count = sequence.count(aa)
        charge -= count / (1 + 10 ** (pKa[aa] - pH))
    
    return charge


def extract_kmers(sequence: str, k: int = 3) -> Dict[str, int]:
    """
    Extract k-mer frequencies from sequence
    
    Args:
        sequence: Amino acid sequence
        k: K-mer length
    
    Returns:
        Dictionary of k-mer counts
    """
    sequence = clean_sequence(sequence)
    kmers = {}
    
    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i+k]
        if all(aa in STANDARD_AA for aa in kmer):
            kmers[kmer] = kmers.get(kmer, 0) + 1
    
    return kmers


def kmer_to_vector(sequence: str, k: int = 3, normalize: bool = True) -> np.ndarray:
    """
    Convert sequence to k-mer frequency vector
    
    Args:
        sequence: Amino acid sequence
        k: K-mer length
        normalize: Normalize by sequence length
    
    Returns:
        K-mer frequency vector
    """
    # Generate all possible k-mers
    amino_acids = sorted(STANDARD_AA)
    
    # For k=3, this creates 8000 possible k-mers (20^3)
    from itertools import product
    all_kmers = [''.join(kmer) for kmer in product(amino_acids, repeat=k)]
    kmer_to_idx = {kmer: idx for idx, kmer in enumerate(all_kmers)}
    
    # Count k-mers in sequence
    kmer_counts = extract_kmers(sequence, k)
    
    # Create vector
    vector = np.zeros(len(all_kmers))
    for kmer, count in kmer_counts.items():
        if kmer in kmer_to_idx:
            vector[kmer_to_idx[kmer]] = count
    
    # Normalize
    if normalize and len(sequence) >= k:
        vector = vector / (len(sequence) - k + 1)
    
    return vector


def calculate_sequence_similarity(seq1: str, seq2: str) -> float:
    """
    Calculate sequence identity between two sequences
    
    Args:
        seq1: First sequence
        seq2: Second sequence
    
    Returns:
        Sequence identity (0-1)
    """
    seq1 = clean_sequence(seq1)
    seq2 = clean_sequence(seq2)
    
    if not seq1 or not seq2:
        return 0.0
    
    # Simple identity calculation
    min_len = min(len(seq1), len(seq2))
    matches = sum(1 for i in range(min_len) if seq1[i] == seq2[i])
    
    return matches / max(len(seq1), len(seq2))


def remove_duplicate_sequences(
    sequences: List[str], 
    threshold: float = 0.95
) -> List[int]:
    """
    Identify duplicate sequences based on identity threshold
    
    Args:
        sequences: List of protein sequences
        threshold: Identity threshold for considering sequences as duplicates
    
    Returns:
        List of indices to keep
    """
    n = len(sequences)
    keep_indices = []
    removed = set()
    
    for i in range(n):
        if i in removed:
            continue
        
        keep_indices.append(i)
        
        # Compare with remaining sequences
        for j in range(i + 1, n):
            if j not in removed:
                similarity = calculate_sequence_similarity(sequences[i], sequences[j])
                if similarity >= threshold:
                    removed.add(j)
    
    return keep_indices


def parse_fasta(fasta_content: str) -> List[Tuple[str, str]]:
    """
    Parse FASTA format content
    
    Args:
        fasta_content: FASTA format string
    
    Returns:
        List of (header, sequence) tuples
    """
    sequences = []
    current_header = None
    current_sequence = []
    
    for line in fasta_content.split('\n'):
        line = line.strip()
        if not line:
            continue
        
        if line.startswith('>'):
            # Save previous sequence
            if current_header is not None:
                sequences.append((current_header, ''.join(current_sequence)))
            
            # Start new sequence
            current_header = line[1:]
            current_sequence = []
        else:
            current_sequence.append(line)
    
    # Save last sequence
    if current_header is not None:
        sequences.append((current_header, ''.join(current_sequence)))
    
    return sequences


def format_fasta(header: str, sequence: str, line_length: int = 60) -> str:
    """
    Format sequence as FASTA
    
    Args:
        header: Sequence header
        sequence: Amino acid sequence
        line_length: Characters per line
    
    Returns:
        FASTA formatted string
    """
    lines = [f">{header}"]
    for i in range(0, len(sequence), line_length):
        lines.append(sequence[i:i+line_length])
    
    return '\n'.join(lines)
