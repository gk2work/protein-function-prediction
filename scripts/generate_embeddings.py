"""
Wrapper script to run embedding generation
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import and run the embedding generator
from src.embedding_generator import main

if __name__ == '__main__':
    main()
