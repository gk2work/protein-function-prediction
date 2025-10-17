"""
Wrapper script to run the FastAPI inference server
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import and run the API
from src.inference_api import app
import uvicorn

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run the protein function prediction API')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    
    args = parser.parse_args()
    
    uvicorn.run(
        "src.inference_api:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )
