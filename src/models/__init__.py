"""Neural network models for protein function prediction"""

from .multimodal_fusion import MultiModalEncoder
from .hierarchical_classifier import HierarchicalGOPredictor
from .attention_modules import HierarchicalAttention, CrossModalAttention

__all__ = [
    "MultiModalEncoder",
    "HierarchicalGOPredictor",
    "HierarchicalAttention",
    "CrossModalAttention"
]
