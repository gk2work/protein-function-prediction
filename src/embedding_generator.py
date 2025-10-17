"""
Feature extraction and embedding generation module
Generates ESM2 embeddings, k-mer features, and physicochemical properties
"""

import os
import pickle
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from transformers import EsmModel, EsmTokenizer

from .utils.config import Config
from .utils.sequence_utils import (
    kmer_to_vector,
    calculate_sequence_properties
)


class EmbeddingGenerator:
    """Generate multi-modal protein features"""
    
    def __init__(self, config: Config, device: str = 'cuda'):
        self.config = config
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Initialize ESM2 model
        print(f"Loading ESM2 model: {config.model.esm_model_name}")
        self.esm_model = EsmModel.from_pretrained(config.model.esm_model_name)
        self.esm_tokenizer = EsmTokenizer.from_pretrained(config.model.esm_model_name)
        self.esm_model.to(self.device)
        self.esm_model.eval()
        
        print(f"Using device: {self.device}")
    
    def generate_esm2_embeddings(
        self,
        sequences: Dict[str, str],
        batch_size: int = 8,
        pooling: str = 'mean'
    ) -> Dict[str, np.ndarray]:
        """
        Generate ESM2 embeddings for protein sequences
        
        Args:
            sequences: Dictionary of protein_id -> sequence
            batch_size: Batch size for processing
            pooling: Pooling strategy ('mean', 'cls', or 'max')
        
        Returns:
            Dictionary of protein_id -> embedding vector
        """
        print(f"Generating ESM2 embeddings for {len(sequences)} sequences...")
        
        embeddings = {}
        protein_ids = list(sequences.keys())
        
        with torch.no_grad():
            for i in tqdm(range(0, len(protein_ids), batch_size), desc="ESM2 embeddings"):
                batch_ids = protein_ids[i:i+batch_size]
                batch_seqs = [sequences[pid] for pid in batch_ids]
                
                # Tokenize
                inputs = self.esm_tokenizer(
                    batch_seqs,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=self.config.data.max_sequence_length
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Generate embeddings
                outputs = self.esm_model(**inputs)
                
                # Apply pooling
                if pooling == 'mean':
                    # Mean pooling over sequence length
                    attention_mask = inputs['attention_mask'].unsqueeze(-1)
                    embeddings_batch = (outputs.last_hidden_state * attention_mask).sum(1) / attention_mask.sum(1)
                elif pooling == 'cls':
                    # Use CLS token (first token)
                    embeddings_batch = outputs.last_hidden_state[:, 0, :]
                elif pooling == 'max':
                    # Max pooling
                    embeddings_batch = outputs.last_hidden_state.max(1)[0]
                else:
                    raise ValueError(f"Unknown pooling strategy: {pooling}")
                
                # Store embeddings
                embeddings_batch = embeddings_batch.cpu().numpy()
                for j, pid in enumerate(batch_ids):
                    embeddings[pid] = embeddings_batch[j]
        
        return embeddings
    
    def generate_kmer_features(
        self,
        sequences: Dict[str, str],
        k: int = 3
    ) -> Dict[str, np.ndarray]:
        """
        Generate k-mer frequency features
        
        Args:
            sequences: Dictionary of protein_id -> sequence
            k: K-mer length
        
        Returns:
            Dictionary of protein_id -> k-mer feature vector
        """
        print(f"Generating {k}-mer features for {len(sequences)} sequences...")
        
        kmer_features = {}
        
        for protein_id, sequence in tqdm(sequences.items(), desc=f"{k}-mer features"):
            kmer_vector = kmer_to_vector(sequence, k=k, normalize=True)
            kmer_features[protein_id] = kmer_vector
        
        return kmer_features
    
    def generate_physicochemical_features(
        self,
        sequences: Dict[str, str]
    ) -> Dict[str, np.ndarray]:
        """
        Generate physicochemical property features
        
        Args:
            sequences: Dictionary of protein_id -> sequence
        
        Returns:
            Dictionary of protein_id -> property feature vector
        """
        print(f"Generating physicochemical features for {len(sequences)} sequences...")
        
        property_features = {}
        
        for protein_id, sequence in tqdm(sequences.items(), desc="Properties"):
            properties = calculate_sequence_properties(sequence)
            
            # Extract key properties as feature vector
            feature_vector = np.array([
                properties.get('length', 0),
                properties.get('molecular_weight', 0) / 100000,  # Normalize
                properties.get('aromaticity', 0),
                properties.get('instability_index', 0) / 100,
                properties.get('isoelectric_point', 0) / 14,
                properties.get('gravy', 0),
                properties.get('helix_fraction', 0),
                properties.get('turn_fraction', 0),
                properties.get('sheet_fraction', 0),
                properties.get('charge_at_pH7', 0) / 100,
            ])
            
            # Add amino acid composition (20 features)
            aa_composition = np.array([
                properties.get(f'aa_{aa}_percent', 0)
                for aa in 'ACDEFGHIKLMNPQRSTVWY'
            ])
            
            # Concatenate all features
            feature_vector = np.concatenate([feature_vector, aa_composition])
            property_features[protein_id] = feature_vector
        
        return property_features
    
    def generate_all_features(
        self,
        sequences: Dict[str, str],
        batch_size: int = 8,
        k: int = 3
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Generate all feature types for sequences
        
        Args:
            sequences: Dictionary of protein_id -> sequence
            batch_size: Batch size for ESM2 processing
            k: K-mer length
        
        Returns:
            Dictionary with all feature types
        """
        print("="*60)
        print("Generating all features")
        print("="*60)
        
        # Generate ESM2 embeddings
        esm2_embeddings = self.generate_esm2_embeddings(sequences, batch_size)
        
        # Generate k-mer features
        kmer_features = self.generate_kmer_features(sequences, k)
        
        # Generate physicochemical features
        property_features = self.generate_physicochemical_features(sequences)
        
        # Combine all features
        all_features = {
            'esm2': esm2_embeddings,
            'kmer': kmer_features,
            'properties': property_features
        }
        
        print("Feature generation completed!")
        return all_features
    
    def save_features(
        self,
        features: Dict[str, Dict[str, np.ndarray]],
        output_path: str
    ):
        """Save features to disk"""
        print(f"Saving features to {output_path}...")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(features, f)
        
        print("Features saved successfully!")
    
    @staticmethod
    def load_features(input_path: str) -> Dict[str, Dict[str, np.ndarray]]:
        """Load features from disk"""
        print(f"Loading features from {input_path}...")
        
        with open(input_path, 'rb') as f:
            features = pickle.load(f)
        
        print("Features loaded successfully!")
        return features
    
    def process_dataset_split(
        self,
        data_path: str,
        output_path: str,
        batch_size: int = 8
    ):
        """
        Process a single dataset split (train/val/test)
        
        Args:
            data_path: Path to pickled data split
            output_path: Path to save features
            batch_size: Batch size for processing
        """
        # Load data
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        sequences = data['sequences']
        
        # Generate features
        features = self.generate_all_features(sequences, batch_size)
        
        # Add annotations to features
        features['annotations'] = data['annotations']
        
        # Save features
        self.save_features(features, output_path)


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate protein embeddings and features')
    parser.add_argument('--input', required=True, help='Input data file (pickle)')
    parser.add_argument('--output', required=True, help='Output features file')
    parser.add_argument('--config', help='Path to config file')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config(args.config) if args.config else Config()
    
    # Generate features
    generator = EmbeddingGenerator(config, device=args.device)
    generator.process_dataset_split(args.input, args.output, args.batch_size)


if __name__ == '__main__':
    main()
