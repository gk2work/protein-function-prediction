"""
Wrapper script to run model training
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import and run the training pipeline
from src.training_pipeline import main

if __name__ == '__main__':
    main()
