"""
Wrapper script to run the Streamlit UI
"""

import sys
import os
import subprocess

if __name__ == '__main__':
    # Get the path to the UI file
    ui_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ui', 'streamlit_app.py')
    
    # Run streamlit
    subprocess.run(['streamlit', 'run', ui_path])
