"""Utility modules for protein function prediction"""

from .config import Config
from .sequence_utils import (
    validate_sequence,
    clean_sequence,
    calculate_sequence_properties
)
from .go_utils import (
    load_go_hierarchy,
    propagate_annotations,
    get_go_ancestors
)

__all__ = [
    "Config",
    "validate_sequence",
    "clean_sequence",
    "calculate_sequence_properties",
    "load_go_hierarchy",
    "propagate_annotations",
    "get_go_ancestors"
]
