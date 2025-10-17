"""
Wrapper script to run data preprocessing
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import and run the preprocessing
from src.data_preprocessing import main

if __name__ == '__main__':
    main()
