"""
Data preprocessing module for protein function prediction
Handles data collection, cleaning, and splitting
"""

import os
import pickle
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
import numpy as np
from tqdm import tqdm

from .utils.config import Config
from .utils.sequence_utils import (
    validate_sequence,
    clean_sequence,
    remove_duplicate_sequences,
    parse_fasta
)
from .utils.go_utils import (
    GOGraph,
    load_go_hierarchy,
    parse_gaf_file,
    propagate_annotations
)


class DataPreprocessor:
    """Main data preprocessing class"""
    
    def __init__(self, config: Config):
        self.config = config
        self.go_graph = None
        self.protein_sequences = {}
        self.protein_annotations = {}
        
    def load_uniprot_data(self, fasta_file: str) -> Dict[str, str]:
        """
        Load protein sequences from UniProt FASTA file
        
        Args:
            fasta_file: Path to FASTA file
        
        Returns:
            Dictionary mapping protein IDs to sequences
        """
        print(f"Loading UniProt data from {fasta_file}...")
        
        with open(fasta_file, 'r') as f:
            fasta_content = f.read()
        
        sequences = parse_fasta(fasta_content)
        
        protein_dict = {}
        for header, sequence in tqdm(sequences, desc="Processing sequences"):
            # Extract protein ID from header
            protein_id = header.split('|')[1] if '|' in header else header.split()[0]
            
            # Clean and validate sequence
            clean_seq = clean_sequence(sequence)
            
            if validate_sequence(clean_seq):
                # Filter by length
                if (self.config.data.min_sequence_length <= len(clean_seq) <= 
                    self.config.data.max_sequence_length):
                    protein_dict[protein_id] = clean_seq
        
        print(f"Loaded {len(protein_dict)} valid protein sequences")
        return protein_dict
    
    def load_go_annotations(
        self, 
        gaf_file: str,
        evidence_codes: Optional[Set[str]] = None
    ) -> Dict[str, Set[str]]:
        """
        Load GO annotations from GAF file
        
        Args:
            gaf_file: Path to GAF file
            evidence_codes: Evidence codes to include (None = all except IEA)
        
        Returns:
            Dictionary mapping protein IDs to GO term sets
        """
        print(f"Loading GO annotations from {gaf_file}...")
        
        # Default: exclude IEA (Inferred from Electronic Annotation)
        if evidence_codes is None:
            # Include only experimental and curated evidence
            evidence_codes = {
                'EXP', 'IDA', 'IPI', 'IMP', 'IGI', 'IEP',  # Experimental
                'TAS', 'IC',  # Author statement and curator
                'ISS', 'ISO', 'ISA', 'ISM', 'IGC', 'IBA', 'IBD', 'IKR', 'IRD'  # Computational
            }
        
        annotations = parse_gaf_file(gaf_file, evidence_codes)
        
        print(f"Loaded annotations for {len(annotations)} proteins")
        return annotations
    
    def load_go_hierarchy(self, obo_file: str) -> GOGraph:
        """
        Load GO hierarchy from OBO file
        
        Args:
            obo_file: Path to GO OBO file
        
        Returns:
            GOGraph object
        """
        print(f"Loading GO hierarchy from {obo_file}...")
        self.go_graph = load_go_hierarchy(obo_file)
        
        # Print statistics
        total_terms = len(self.go_graph.graph.nodes())
        mf_terms = len(self.go_graph.get_terms_by_namespace('MF'))
        bp_terms = len(self.go_graph.get_terms_by_namespace('BP'))
        cc_terms = len(self.go_graph.get_terms_by_namespace('CC'))
        
        print(f"Loaded GO hierarchy:")
        print(f"  Total terms: {total_terms}")
        print(f"  MF terms: {mf_terms}")
        print(f"  BP terms: {bp_terms}")
        print(f"  CC terms: {cc_terms}")
        
        return self.go_graph
    
    def filter_annotations(
        self,
        sequences: Dict[str, str],
        annotations: Dict[str, Set[str]],
        min_annotations: int = 1,
        max_annotations: int = 1000
    ) -> Tuple[Dict[str, str], Dict[str, Set[str]]]:
        """
        Filter proteins and annotations
        
        Args:
            sequences: Protein sequences
            annotations: GO annotations
            min_annotations: Minimum number of annotations per protein
            max_annotations: Maximum number of annotations per protein
        
        Returns:
            Filtered sequences and annotations
        """
        print("Filtering annotations...")
        
        filtered_sequences = {}
        filtered_annotations = {}
        
        for protein_id in tqdm(sequences.keys(), desc="Filtering"):
            if protein_id not in annotations:
                continue
            
            # Get annotations for this protein
            protein_annots = annotations[protein_id]
            
            # Filter obsolete terms
            valid_annots = {
                term for term in protein_annots 
                if not self.go_graph.is_obsolete(term) and 
                term in self.go_graph.graph.nodes()
            }
            
            # Check annotation count
            if min_annotations <= len(valid_annots) <= max_annotations:
                filtered_sequences[protein_id] = sequences[protein_id]
                filtered_annotations[protein_id] = valid_annots
        
        print(f"Filtered to {len(filtered_sequences)} proteins with valid annotations")
        return filtered_sequences, filtered_annotations
    
    def propagate_all_annotations(
        self,
        annotations: Dict[str, Set[str]]
    ) -> Dict[str, Set[str]]:
        """
        Propagate all annotations up the GO hierarchy
        
        Args:
            annotations: Original annotations
        
        Returns:
            Propagated annotations
        """
        print("Propagating annotations up GO hierarchy...")
        
        propagated = {}
        for protein_id, terms in tqdm(annotations.items(), desc="Propagating"):
            propagated[protein_id] = propagate_annotations(terms, self.go_graph)
        
        return propagated
    
    def remove_duplicates(
        self,
        sequences: Dict[str, str],
        threshold: float = None
    ) -> Dict[str, str]:
        """
        Remove duplicate sequences based on identity threshold
        
        Args:
            sequences: Protein sequences
            threshold: Identity threshold (default from config)
        
        Returns:
            Deduplicated sequences
        """
        if threshold is None:
            threshold = self.config.data.sequence_identity_threshold
        
        print(f"Removing duplicates (threshold={threshold})...")
        
        protein_ids = list(sequences.keys())
        sequence_list = [sequences[pid] for pid in protein_ids]
        
        keep_indices = remove_duplicate_sequences(sequence_list, threshold)
        
        deduplicated = {
            protein_ids[i]: sequences[protein_ids[i]] 
            for i in keep_indices
        }
        
        print(f"Removed {len(sequences) - len(deduplicated)} duplicate sequences")
        return deduplicated
    
    def create_splits(
        self,
        sequences: Dict[str, str],
        annotations: Dict[str, Set[str]],
        random_seed: int = 42
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Create train/validation/test splits
        
        Args:
            sequences: Protein sequences
            annotations: GO annotations
            random_seed: Random seed for reproducibility
        
        Returns:
            Train, validation, and test dictionaries
        """
        print("Creating data splits...")
        
        np.random.seed(random_seed)
        
        # Get protein IDs
        protein_ids = list(sequences.keys())
        n_proteins = len(protein_ids)
        
        # Shuffle
        np.random.shuffle(protein_ids)
        
        # Calculate split indices
        train_end = int(n_proteins * self.config.data.train_split)
        val_end = train_end + int(n_proteins * self.config.data.val_split)
        
        # Split protein IDs
        train_ids = protein_ids[:train_end]
        val_ids = protein_ids[train_end:val_end]
        test_ids = protein_ids[val_end:]
        
        # Create split dictionaries
        train_data = {
            'sequences': {pid: sequences[pid] for pid in train_ids},
            'annotations': {pid: annotations[pid] for pid in train_ids}
        }
        
        val_data = {
            'sequences': {pid: sequences[pid] for pid in val_ids},
            'annotations': {pid: annotations[pid] for pid in val_ids}
        }
        
        test_data = {
            'sequences': {pid: sequences[pid] for pid in test_ids},
            'annotations': {pid: annotations[pid] for pid in test_ids}
        }
        
        print(f"Split sizes:")
        print(f"  Train: {len(train_ids)} proteins")
        print(f"  Validation: {len(val_ids)} proteins")
        print(f"  Test: {len(test_ids)} proteins")
        
        return train_data, val_data, test_data
    
    def compute_go_term_statistics(
        self,
        annotations: Dict[str, Set[str]]
    ) -> Dict[str, int]:
        """
        Compute GO term frequency statistics
        
        Args:
            annotations: GO annotations
        
        Returns:
            Dictionary of GO term frequencies
        """
        term_counts = defaultdict(int)
        
        for protein_annots in annotations.values():
            for term in protein_annots:
                term_counts[term] += 1
        
        return dict(term_counts)
    
    def save_processed_data(
        self,
        train_data: Dict,
        val_data: Dict,
        test_data: Dict,
        output_dir: str
    ):
        """
        Save processed data to disk
        
        Args:
            train_data: Training data
            val_data: Validation data
            test_data: Test data
            output_dir: Output directory
        """
        print(f"Saving processed data to {output_dir}...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save splits
        with open(os.path.join(output_dir, 'train.pkl'), 'wb') as f:
            pickle.dump(train_data, f)
        
        with open(os.path.join(output_dir, 'val.pkl'), 'wb') as f:
            pickle.dump(val_data, f)
        
        with open(os.path.join(output_dir, 'test.pkl'), 'wb') as f:
            pickle.dump(test_data, f)
        
        # Save GO graph
        go_graph_path = os.path.join(output_dir, 'go_hierarchy.json')
        self.go_graph.save(go_graph_path)
        
        # Save statistics
        all_annotations = {}
        all_annotations.update(train_data['annotations'])
        all_annotations.update(val_data['annotations'])
        all_annotations.update(test_data['annotations'])
        
        term_stats = self.compute_go_term_statistics(all_annotations)
        
        stats = {
            'n_train': len(train_data['sequences']),
            'n_val': len(val_data['sequences']),
            'n_test': len(test_data['sequences']),
            'n_total_proteins': len(all_annotations),
            'n_go_terms': len(term_stats),
            'n_mf_terms': len(self.go_graph.get_terms_by_namespace('MF')),
            'n_bp_terms': len(self.go_graph.get_terms_by_namespace('BP')),
            'n_cc_terms': len(self.go_graph.get_terms_by_namespace('CC')),
            'term_frequencies': term_stats
        }
        
        with open(os.path.join(output_dir, 'statistics.json'), 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("Data saved successfully!")
    
    def run_full_pipeline(
        self,
        uniprot_fasta: str,
        gaf_file: str,
        go_obo: str,
        output_dir: str
    ):
        """
        Run complete preprocessing pipeline
        
        Args:
            uniprot_fasta: Path to UniProt FASTA file
            gaf_file: Path to GAF annotation file
            go_obo: Path to GO OBO file
            output_dir: Output directory for processed data
        """
        print("="*60)
        print("Starting data preprocessing pipeline")
        print("="*60)
        
        # Load GO hierarchy
        self.load_go_hierarchy(go_obo)
        
        # Load sequences
        sequences = self.load_uniprot_data(uniprot_fasta)
        
        # Load annotations
        annotations = self.load_go_annotations(gaf_file)
        
        # Filter annotations
        sequences, annotations = self.filter_annotations(sequences, annotations)
        
        # Propagate annotations
        annotations = self.propagate_all_annotations(annotations)
        
        # Remove duplicates
        sequences = self.remove_duplicates(sequences)
        
        # Filter again after deduplication
        annotations = {
            pid: annots for pid, annots in annotations.items() 
            if pid in sequences
        }
        
        # Create splits
        train_data, val_data, test_data = self.create_splits(sequences, annotations)
        
        # Save processed data
        self.save_processed_data(train_data, val_data, test_data, output_dir)
        
        print("="*60)
        print("Preprocessing pipeline completed successfully!")
        print("="*60)


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess protein function prediction data')
    parser.add_argument('--uniprot', required=True, help='Path to UniProt FASTA file')
    parser.add_argument('--gaf', required=True, help='Path to GAF annotation file')
    parser.add_argument('--obo', required=True, help='Path to GO OBO file')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--config', help='Path to config file')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config(args.config) if args.config else Config()
    
    # Run preprocessing
    preprocessor = DataPreprocessor(config)
    preprocessor.run_full_pipeline(
        args.uniprot,
        args.gaf,
        args.obo,
        args.output
    )


if __name__ == '__main__':
    main()
