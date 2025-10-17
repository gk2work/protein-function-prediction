"""
Create a demo model for testing the API without full training
This creates a minimal model checkpoint that the API can load
"""

import sys
import os
import torch
import pickle
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.hierarchical_classifier import HierarchicalGOPredictor
from src.utils.config import Config


def create_demo_model():
    """Create a demo model with minimal GO terms"""
    
    print("="*60)
    print("Creating Demo Model")
    print("="*60)
    print()
    
    # Create output directory
    output_dir = "models/demo"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load config
    config = Config()
    
    # Create minimal GO term indices (just a few terms for demo)
    go_term_indices = {
        'MF': {
            'GO:0003824': 0,  # catalytic activity
            'GO:0005515': 1,  # protein binding
            'GO:0016740': 2,  # transferase activity
        },
        'BP': {
            'GO:0008152': 0,  # metabolic process
            'GO:0009987': 1,  # cellular process
            'GO:0065007': 2,  # biological regulation
        },
        'CC': {
            'GO:0005737': 0,  # cytoplasm
            'GO:0005623': 1,  # cell
            'GO:0016020': 2,  # membrane
        }
    }
    
    # Save GO term indices
    indices_path = os.path.join(output_dir, 'go_term_indices.pkl')
    with open(indices_path, 'wb') as f:
        pickle.dump(go_term_indices, f)
    print(f"✓ Saved GO term indices to {indices_path}")
    
    # Create model
    model = HierarchicalGOPredictor(
        esm_dim=config.model.esm_dim,
        kmer_dim=config.model.kmer_dim,
        prop_dim=config.model.property_dim,
        hidden_dim=config.model.hidden_dim,
        fusion_dim=config.model.fusion_dim,
        num_mf_terms=len(go_term_indices['MF']),
        num_bp_terms=len(go_term_indices['BP']),
        num_cc_terms=len(go_term_indices['CC']),
        dropout=config.model.dropout
    )
    
    print(f"✓ Created model with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Save model checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config,
        'epoch': 0,
        'best_fmax': 0.0
    }
    
    model_path = os.path.join(output_dir, 'best_model.pt')
    torch.save(checkpoint, model_path)
    print(f"✓ Saved model checkpoint to {model_path}")
    
    # Create minimal GO hierarchy
    go_hierarchy = {
        'terms': {
            'GO:0003824': {'name': 'catalytic activity', 'namespace': 'molecular_function', 'parents': []},
            'GO:0005515': {'name': 'protein binding', 'namespace': 'molecular_function', 'parents': []},
            'GO:0016740': {'name': 'transferase activity', 'namespace': 'molecular_function', 'parents': ['GO:0003824']},
            'GO:0008152': {'name': 'metabolic process', 'namespace': 'biological_process', 'parents': []},
            'GO:0009987': {'name': 'cellular process', 'namespace': 'biological_process', 'parents': []},
            'GO:0065007': {'name': 'biological regulation', 'namespace': 'biological_process', 'parents': []},
            'GO:0005737': {'name': 'cytoplasm', 'namespace': 'cellular_component', 'parents': ['GO:0005623']},
            'GO:0005623': {'name': 'cell', 'namespace': 'cellular_component', 'parents': []},
            'GO:0016020': {'name': 'membrane', 'namespace': 'cellular_component', 'parents': []},
        },
        'children': {
            'GO:0003824': ['GO:0016740'],
            'GO:0005623': ['GO:0005737'],
        }
    }
    
    hierarchy_path = os.path.join(output_dir, 'go_hierarchy.json')
    with open(hierarchy_path, 'w') as f:
        json.dump(go_hierarchy, f, indent=2)
    print(f"✓ Saved GO hierarchy to {hierarchy_path}")
    
    # Create config file
    config_path = os.path.join(output_dir, 'config.yaml')
    config.save_to_yaml(config_path)
    print(f"✓ Saved config to {config_path}")
    
    print()
    print("="*60)
    print("Demo model created successfully!")
    print("="*60)
    print()
    print("To use this model with the API:")
    print(f"  python -m src.inference_api --model-path {model_path} --config-path {config_path} --go-graph-path {hierarchy_path}")
    print()
    print("Or set environment variables:")
    print(f"  MODEL_PATH={model_path}")
    print(f"  CONFIG_PATH={config_path}")
    print(f"  GO_GRAPH_PATH={hierarchy_path}")
    print()


if __name__ == '__main__':
    create_demo_model()
