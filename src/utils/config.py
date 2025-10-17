"""Configuration management for the protein function prediction system"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class DataConfig:
    """Data processing configuration"""
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    features_dir: str = "data/features"
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    max_sequence_length: int = 1024
    min_sequence_length: int = 50
    sequence_identity_threshold: float = 0.95


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    esm_model_name: str = "facebook/esm2_t33_650M_UR50D"
    esm_dim: int = 1280
    kmer_dim: int = 8000
    property_dim: int = 30  # Updated to match actual property features
    hidden_dim: int = 512
    fusion_dim: int = 256
    num_attention_heads: int = 8
    dropout: float = 0.3
    use_hierarchy: bool = True


@dataclass
class TrainingConfig:
    """Training configuration"""
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    gradient_clip: float = 1.0
    early_stopping_patience: int = 10
    save_checkpoint_every: int = 5
    use_mixed_precision: bool = True
    num_workers: int = 4


@dataclass
class LossConfig:
    """Loss function configuration"""
    hierarchy_weight: float = 0.5
    label_smoothing: float = 0.1
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0


@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    threshold_range: tuple = (0.01, 1.0, 0.01)
    metrics: list = field(default_factory=lambda: ["fmax", "aupr", "smin"])
    domains: list = field(default_factory=lambda: ["MF", "BP", "CC"])


@dataclass
class DatabaseConfig:
    """Database configuration"""
    mongodb_uri: str = field(default_factory=lambda: os.getenv("MONGODB_URI", ""))
    mongodb_db_name: str = field(default_factory=lambda: os.getenv("MONGODB_DB_NAME", "protein_function_prediction"))


@dataclass
class APIConfig:
    """API configuration"""
    host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    model_path: str = field(default_factory=lambda: os.getenv("MODEL_PATH", "models/best_model.pt"))
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "cpu"))


class Config:
    """Main configuration class"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.loss = LossConfig()
        self.evaluation = EvaluationConfig()
        self.database = DatabaseConfig()
        self.api = APIConfig()
        
        if config_path and os.path.exists(config_path):
            self.load_from_yaml(config_path)
    
    def load_from_yaml(self, config_path: str):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        if 'data' in config_dict:
            self._update_dataclass(self.data, config_dict['data'])
        if 'model' in config_dict:
            self._update_dataclass(self.model, config_dict['model'])
        if 'training' in config_dict:
            self._update_dataclass(self.training, config_dict['training'])
        if 'loss' in config_dict:
            self._update_dataclass(self.loss, config_dict['loss'])
        if 'evaluation' in config_dict:
            self._update_dataclass(self.evaluation, config_dict['evaluation'])
        if 'database' in config_dict:
            self._update_dataclass(self.database, config_dict['database'])
        if 'api' in config_dict:
            self._update_dataclass(self.api, config_dict['api'])
    
    def save_to_yaml(self, config_path: str):
        """Save configuration to YAML file"""
        config_dict = {
            'data': self._dataclass_to_dict(self.data),
            'model': self._dataclass_to_dict(self.model),
            'training': self._dataclass_to_dict(self.training),
            'loss': self._dataclass_to_dict(self.loss),
            'evaluation': self._dataclass_to_dict(self.evaluation),
            'database': self._dataclass_to_dict(self.database),
            'api': self._dataclass_to_dict(self.api)
        }
        
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    @staticmethod
    def _update_dataclass(obj, updates: Dict[str, Any]):
        """Update dataclass fields from dictionary"""
        for key, value in updates.items():
            if hasattr(obj, key):
                setattr(obj, key, value)
    
    @staticmethod
    def _dataclass_to_dict(obj) -> Dict[str, Any]:
        """Convert dataclass to dictionary"""
        result = {}
        for k, v in obj.__dict__.items():
            if not k.startswith('_'):
                # Convert tuples to lists for YAML serialization
                if isinstance(v, tuple):
                    result[k] = list(v)
                else:
                    result[k] = v
        return result
    
    def __repr__(self) -> str:
        return (
            f"Config(\n"
            f"  data={self.data},\n"
            f"  model={self.model},\n"
            f"  training={self.training},\n"
            f"  loss={self.loss},\n"
            f"  evaluation={self.evaluation},\n"
            f"  database={self.database},\n"
            f"  api={self.api}\n"
            f")"
        )
