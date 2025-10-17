"""
Protein Function Prediction System
CAFA5-style GO term prediction from amino acid sequences
"""

__version__ = "1.0.0"
__author__ = "Bioinformatics ML Research Team"

from . import utils
from . import models

__all__ = ["utils", "models"]
