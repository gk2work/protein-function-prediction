"""
FastAPI inference service for protein function prediction
Production-ready API with caching and batch processing
"""

import os
import time
import pickle
import torch
import numpy as np
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import uvicorn

from .utils.config import Config
from .utils.sequence_utils import validate_sequence, clean_sequence
from .utils.go_utils import GOGraph
from .models.hierarchical_classifier import HierarchicalGOPredictor
from .embedding_generator import EmbeddingGenerator


# API Models
class ProteinSequence(BaseModel):
    """Input protein sequence"""
    sequence: str = Field(..., description="Amino acid sequence")
    protein_id: Optional[str] = Field(None, description="Optional protein identifier")
    confidence_threshold: float = Field(0.5, ge=0.0, le=1.0, description="Confidence threshold")
    include_hierarchy: bool = Field(True, description="Include GO hierarchy in results")
    top_k: Optional[int] = Field(None, ge=1, le=100, description="Return top K predictions")
    
    @validator('sequence')
    def validate_sequence_format(cls, v):
        """Validate amino acid sequence"""
        cleaned = clean_sequence(v)
        if not validate_sequence(cleaned):
            raise ValueError("Invalid amino acid sequence")
        if len(cleaned) < 10:
            raise ValueError("Sequence too short (minimum 10 amino acids)")
        if len(cleaned) > 5000:
            raise ValueError("Sequence too long (maximum 5000 amino acids)")
        return cleaned


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    sequences: List[ProteinSequence] = Field(..., max_items=100)


class GOTermPrediction(BaseModel):
    """Single GO term prediction"""
    go_id: str
    go_name: str
    namespace: str
    confidence: float
    parents: Optional[List[str]] = None


class PredictionResponse(BaseModel):
    """Prediction response"""
    protein_id: str
    sequence_length: int
    predictions: Dict[str, List[GOTermPrediction]]
    processing_time: float
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    results: List[PredictionResponse]
    total_processing_time: float


class ModelInfo(BaseModel):
    """Model information"""
    model_version: str
    model_type: str
    num_parameters: int
    go_terms: Dict[str, int]
    last_updated: str


# Global model cache
class ModelCache:
    """Cache for loaded models"""
    
    def __init__(self):
        self.model = None
        self.embedding_generator = None
        self.go_graph = None
        self.go_term_indices = None
        self.config = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def load_model(
        self,
        model_path: str,
        config_path: str,
        go_graph_path: str
    ):
        """Load model and dependencies"""
        print("Loading model...")
        
        # Load config
        self.config = Config(config_path)
        
        # Load GO graph
        self.go_graph = GOGraph.load(go_graph_path)
        
        # Load GO term indices
        go_term_indices_path = os.path.join(
            os.path.dirname(model_path),
            'go_term_indices.pkl'
        )
        with open(go_term_indices_path, 'rb') as f:
            self.go_term_indices = pickle.load(f)
        
        # Create model
        self.model = HierarchicalGOPredictor(
            esm_dim=self.config.model.esm_dim,
            kmer_dim=self.config.model.kmer_dim,
            prop_dim=self.config.model.property_dim,
            hidden_dim=self.config.model.hidden_dim,
            fusion_dim=self.config.model.fusion_dim,
            num_mf_terms=len(self.go_term_indices['MF']),
            num_bp_terms=len(self.go_term_indices['BP']),
            num_cc_terms=len(self.go_term_indices['CC']),
            num_attention_heads=self.config.model.num_attention_heads,
            dropout=self.config.model.dropout,
            use_hierarchy=self.config.model.use_hierarchy
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Create embedding generator
        self.embedding_generator = EmbeddingGenerator(self.config, self.device)
        
        print(f"Model loaded successfully on {self.device}")
    
    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None


# Initialize cache
model_cache = ModelCache()

# Create FastAPI app
app = FastAPI(
    title="Protein Function Prediction API",
    description="CAFA5-style GO term prediction from amino acid sequences",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    model_path = os.getenv("MODEL_PATH", "models/production/best_model.pt")
    config_path = os.getenv("CONFIG_PATH", "configs/model_config.yaml")
    go_graph_path = os.getenv("GO_GRAPH_PATH", "data/processed/go_hierarchy.json")
    
    if os.path.exists(model_path):
        try:
            model_cache.load_model(model_path, config_path, go_graph_path)
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("API will start but predictions will fail until model is loaded")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Protein Function Prediction API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model_cache.is_loaded()
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model_cache.is_loaded(),
        "device": model_cache.device if model_cache.is_loaded() else None
    }


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information"""
    if not model_cache.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Count parameters
    num_params = sum(p.numel() for p in model_cache.model.parameters())
    
    return ModelInfo(
        model_version="1.0.0",
        model_type="HierarchicalGOPredictor",
        num_parameters=num_params,
        go_terms={
            "MF": len(model_cache.go_term_indices['MF']),
            "BP": len(model_cache.go_term_indices['BP']),
            "CC": len(model_cache.go_term_indices['CC'])
        },
        last_updated="2024-01-01"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_function(protein: ProteinSequence):
    """
    Predict GO terms for a single protein sequence
    
    Args:
        protein: Protein sequence and parameters
    
    Returns:
        Prediction results with GO terms and confidence scores
    """
    if not model_cache.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        # Generate features
        sequence_dict = {protein.protein_id or "query": protein.sequence}
        
        # ESM2 embeddings
        esm2_emb = model_cache.embedding_generator.generate_esm2_embeddings(
            sequence_dict, batch_size=1
        )
        
        # K-mer features
        kmer_emb = model_cache.embedding_generator.generate_kmer_features(
            sequence_dict, k=3
        )
        
        # Property features
        prop_emb = model_cache.embedding_generator.generate_physicochemical_features(
            sequence_dict
        )
        
        # Convert to tensors
        protein_id = protein.protein_id or "query"
        esm2_tensor = torch.FloatTensor(esm2_emb[protein_id]).unsqueeze(0).to(model_cache.device)
        kmer_tensor = torch.FloatTensor(kmer_emb[protein_id]).unsqueeze(0).to(model_cache.device)
        prop_tensor = torch.FloatTensor(prop_emb[protein_id]).unsqueeze(0).to(model_cache.device)
        
        # Make prediction
        with torch.no_grad():
            logits = model_cache.model(esm2_tensor, kmer_tensor, prop_tensor)
            predictions = {
                domain: torch.sigmoid(logits[domain]).cpu().numpy()[0]
                for domain in ['MF', 'BP', 'CC']
            }
        
        # Format predictions
        formatted_predictions = {}
        
        for domain in ['MF', 'BP', 'CC']:
            domain_predictions = []
            
            # Get term indices
            idx_to_term = {
                idx: term for term, idx in model_cache.go_term_indices[domain].items()
            }
            
            # Get predictions above threshold
            for idx, confidence in enumerate(predictions[domain]):
                if confidence >= protein.confidence_threshold:
                    go_term = idx_to_term[idx]
                    
                    # Get GO term info
                    go_name = model_cache.go_graph.get_name(go_term)
                    parents = list(model_cache.go_graph.get_parents(go_term)) if protein.include_hierarchy else None
                    
                    domain_predictions.append(
                        GOTermPrediction(
                            go_id=go_term,
                            go_name=go_name,
                            namespace=domain,
                            confidence=float(confidence),
                            parents=parents
                        )
                    )
            
            # Sort by confidence
            domain_predictions.sort(key=lambda x: x.confidence, reverse=True)
            
            # Apply top_k filter
            if protein.top_k is not None:
                domain_predictions = domain_predictions[:protein.top_k]
            
            formatted_predictions[domain] = domain_predictions
        
        processing_time = time.time() - start_time
        
        return PredictionResponse(
            protein_id=protein.protein_id or "query",
            sequence_length=len(protein.sequence),
            predictions=formatted_predictions,
            processing_time=processing_time,
            model_version="1.0.0"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict GO terms for multiple protein sequences
    
    Args:
        request: Batch prediction request
    
    Returns:
        Batch prediction results
    """
    if not model_cache.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    results = []
    
    for protein in request.sequences:
        try:
            result = await predict_function(protein)
            results.append(result)
        except Exception as e:
            # Continue with other sequences even if one fails
            print(f"Error predicting {protein.protein_id}: {e}")
            continue
    
    total_time = time.time() - start_time
    
    return BatchPredictionResponse(
        results=results,
        total_processing_time=total_time
    )


@app.post("/model/reload")
async def reload_model(background_tasks: BackgroundTasks):
    """Reload model (admin endpoint)"""
    def reload():
        model_path = os.getenv("MODEL_PATH", "models/production/best_model.pt")
        config_path = os.getenv("CONFIG_PATH", "configs/model_config.yaml")
        go_graph_path = os.getenv("GO_GRAPH_PATH", "data/processed/go_hierarchy.json")
        model_cache.load_model(model_path, config_path, go_graph_path)
    
    background_tasks.add_task(reload)
    return {"message": "Model reload initiated"}


def main():
    """Run API server"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run protein function prediction API')
    parser.add_argument('--host', default='0.0.0.0', help='Host address')
    parser.add_argument('--port', type=int, default=8000, help='Port number')
    parser.add_argument('--model-path', help='Path to model file')
    parser.add_argument('--config-path', help='Path to config file')
    parser.add_argument('--go-graph-path', help='Path to GO graph file')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    
    args = parser.parse_args()
    
    # Set environment variables
    if args.model_path:
        os.environ['MODEL_PATH'] = args.model_path
    if args.config_path:
        os.environ['CONFIG_PATH'] = args.config_path
    if args.go_graph_path:
        os.environ['GO_GRAPH_PATH'] = args.go_graph_path
    
    # Run server
    uvicorn.run(
        "src.inference_api:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == '__main__':
    main()
