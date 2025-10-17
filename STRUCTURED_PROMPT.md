# Structured Prompt for Protein Function Prediction System Development

## Primary Prompt for LLM/Development Assistant

**Role**: Act as a senior bioinformatics machine learning researcher and software architect with expertise in protein function prediction, deep learning, and production system deployment.

**Objective**: Design and implement a comprehensive protein function prediction pipeline that matches or exceeds CAFA5 competition winner performance, specifically targeting Gene Ontology (GO) term prediction from amino acid sequences using state-of-the-art multi-modal deep learning approaches.

## System Requirements

### Core Functionality
The system must predict Gene Ontology terms across three domains:
- **Molecular Function (MF)**: Enzymatic activities, binding functions
- **Biological Process (BP)**: Metabolic pathways, cellular processes  
- **Cellular Component (CC)**: Subcellular localization

### Technical Specifications
- **Input**: Raw amino acid sequences (FASTA format)
- **Output**: Hierarchical GO term predictions with confidence scores
- **Performance**: Fmax > 0.6 (MF), > 0.4 (BP), > 0.7 (CC)
- **Inference**: < 2 seconds per sequence
- **Deployment**: Production-ready API with web interface

## Implementation Requirements

### 1. Data Pipeline (`data_preprocessing.py`)
```python
"""
Required functions and classes:
- UniProtDataLoader: Download and parse UniProt/Swiss-Prot sequences
- CAFADataProcessor: Handle CAFA5 competition dataset format
- GOAnnotationParser: Process Gene Ontology annotations and hierarchy
- SequenceValidator: Remove duplicates, invalid sequences, quality control
- DataSplitter: Create stratified train/val/test splits (70/15/15)
- HierarchyBuilder: Construct GO term parent-child relationships

Key considerations:
- Handle experimental evidence codes (exclude IEA for training)
- Maintain GO term hierarchy consistency
- Balance dataset across taxonomic groups
- Implement sequence identity clustering for fair evaluation
"""

class DataPreprocessor:
    def __init__(self, config):
        pass
    
    def download_datasets(self):
        """Download UniProt, CAFA5, GO.obo files"""
        pass
    
    def clean_sequences(self, sequences):
        """Remove duplicates, invalid amino acids, short sequences"""
        pass
    
    def parse_go_annotations(self, gaf_file):
        """Extract GO annotations with evidence codes"""
        pass
    
    def create_splits(self, data):
        """Generate train/validation/test splits"""
        pass
```

### 2. Feature Extraction (`embedding_generator.py`)
```python
"""
Multi-modal feature extraction combining:
- Protein Language Model embeddings (ESM2, ProtBERT)
- K-mer frequency vectors (k=3,5)
- Physicochemical properties (charge, hydrophobicity, MW)
- Secondary structure predictions
- Domain annotations (InterPro)

Biological relevance:
- ESM2 captures evolutionary patterns and structural information
- K-mers represent local sequence motifs important for function
- Physicochemical properties relate to protein stability and interactions
- Secondary structure influences binding sites and catalytic activity
"""

class FeatureExtractor:
    def __init__(self, model_name="facebook/esm2_t33_650M_UR50D"):
        pass
    
    def extract_esm2_embeddings(self, sequences):
        """Generate contextualized sequence embeddings"""
        pass
    
    def compute_kmer_features(self, sequences, k=3):
        """Calculate k-mer frequency distributions"""
        pass
    
    def extract_physicochemical_properties(self, sequences):
        """Compute charge, hydrophobicity, molecular weight, etc."""
        pass
    
    def predict_secondary_structure(self, sequences):
        """Predict alpha-helix, beta-sheet, coil content"""
        pass
    
    def fuse_multimodal_features(self, feature_dict):
        """Combine different feature types with learned weights"""
        pass
```

### 3. Model Architecture (`model_architecture.py`)
```python
"""
Hierarchical multi-label classifier with GO-aware components:
- Multi-modal encoder for feature fusion
- Hierarchical attention mechanism respecting GO structure
- Domain-specific classification heads (MF, BP, CC)
- Graph neural network for GO term relationships

Biological motivation:
- Hierarchy ensures child terms don't contradict parent predictions
- Attention mechanism focuses on relevant sequence regions
- Multi-task learning shares representations across GO domains
- Graph structure captures functional relationships between terms
"""

class HierarchicalGOPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Multi-modal feature encoder
        self.feature_encoder = MultiModalEncoder(
            esm_dim=1280, kmer_dim=8000, prop_dim=50
        )
        
        # Hierarchical attention
        self.hierarchy_attention = HierarchicalAttention(
            embed_dim=256, go_graph=config.go_graph
        )
        
        # Domain-specific classifiers
        self.mf_classifier = nn.Linear(256, config.num_mf_terms)
        self.bp_classifier = nn.Linear(256, config.num_bp_terms)
        self.cc_classifier = nn.Linear(256, config.num_cc_terms)
    
    def forward(self, esm_emb, kmer_emb, prop_emb):
        """Forward pass with hierarchical constraints"""
        pass
    
    def apply_hierarchy_constraints(self, predictions):
        """Ensure GO hierarchy consistency in predictions"""
        pass

class HierarchicalLoss(nn.Module):
    def __init__(self, go_graph, alpha=0.5):
        """
        Combined loss function:
        - Binary cross-entropy for multi-label classification
        - Hierarchical consistency penalty
        - Label smoothing for noisy annotations
        - Focal loss for class imbalance
        """
        pass
    
    def forward(self, predictions, targets):
        pass
```

### 4. Training Pipeline (`training_pipeline.py`)
```python
"""
Robust training procedure with:
- Mixed precision training for efficiency
- Learning rate scheduling (cosine annealing)
- Early stopping based on validation Fmax
- Model checkpointing and versioning
- Distributed training support

Training strategy:
- Warm-up phase with frozen PLM weights
- Gradual unfreezing of transformer layers
- Curriculum learning from easy to hard examples
- Data augmentation through sequence perturbations
"""

class TrainingPipeline:
    def __init__(self, config):
        self.config = config
        self.model = HierarchicalGOPredictor(config)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.max_epochs
        )
        self.scaler = torch.cuda.amp.GradScaler()
    
    def train_epoch(self, train_loader):
        """Single training epoch with mixed precision"""
        pass
    
    def validate_epoch(self, val_loader):
        """Validation with CAFA metrics"""
        pass
    
    def train(self, train_loader, val_loader):
        """Full training loop with early stopping"""
        pass
```

### 5. Evaluation Metrics (`evaluation_metrics.py`)
```python
"""
CAFA-compliant evaluation metrics:
- Fmax: Maximum F1 score across thresholds (primary metric)
- AUPR: Area under precision-recall curve
- Smin: Minimum semantic distance (for CAFA)
- Hierarchy Violation Rate: Measure of GO consistency

Evaluation protocol:
- Protein-centric evaluation (average across proteins)
- GO-centric evaluation (average across GO terms)
- Temporal holdout validation (newer annotations)
- Cross-species generalization testing
"""

class CAFAEvaluator:
    def __init__(self, go_graph, ic_scores=None):
        """
        go_graph: NetworkX graph of GO hierarchy
        ic_scores: Information content scores for GO terms
        """
        pass
    
    def compute_fmax(self, predictions, targets, domain='all'):
        """Compute maximum F1 score across thresholds"""
        pass
    
    def compute_aupr(self, predictions, targets):
        """Area under precision-recall curve"""
        pass
    
    def compute_smin(self, predictions, targets):
        """Minimum semantic distance (CAFA metric)"""
        pass
    
    def hierarchy_violation_rate(self, predictions):
        """Percentage of predictions violating GO hierarchy"""
        pass
    
    def generate_evaluation_report(self, results):
        """Comprehensive evaluation report with visualizations"""
        pass
```

### 6. Inference API (`inference_api.py`)
```python
"""
Production-ready FastAPI service:
- RESTful endpoints for batch and single predictions
- Input validation and error handling
- Response caching for common sequences
- Rate limiting and authentication
- Monitoring and logging integration

API endpoints:
- POST /predict: Single sequence prediction
- POST /predict/batch: Multiple sequence prediction
- GET /health: Service health check
- GET /model/info: Model metadata and version
"""

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, validator
import torch

app = FastAPI(
    title="Protein Function Prediction API",
    description="CAFA5-style GO term prediction from amino acid sequences",
    version="1.0.0"
)

class ProteinSequence(BaseModel):
    sequence: str
    confidence_threshold: float = 0.5
    include_hierarchy: bool = True
    
    @validator('sequence')
    def validate_sequence(cls, v):
        """Validate amino acid sequence format"""
        pass

class PredictionResponse(BaseModel):
    protein_id: str
    sequence_length: int
    predictions: Dict[str, Dict[str, float]]  # {domain: {go_term: confidence}}
    metadata: Dict[str, Any]
    processing_time: float

@app.post("/predict", response_model=PredictionResponse)
async def predict_function(
    protein: ProteinSequence,
    model: torch.nn.Module = Depends(get_model)
):
    """Predict GO terms for a single protein sequence"""
    pass

@app.post("/predict/batch")
async def predict_batch(sequences: List[ProteinSequence]):
    """Batch prediction for multiple sequences"""
    pass

def get_model():
    """Dependency injection for model loading"""
    pass
```

## Advanced Implementation Guidelines

### Multi-Modal Integration Strategy
```python
"""
Combine heterogeneous data sources:
1. Sequence embeddings (ESM2): Evolutionary and structural patterns
2. Textual embeddings (BERT): GO term descriptions and literature
3. Network embeddings (Node2Vec): Protein-protein interactions
4. Structural features: AlphaFold confidence scores, domain architecture

Integration approaches:
- Early fusion: Concatenate features before classification
- Late fusion: Combine predictions from separate models
- Cross-attention: Learn interactions between modalities
- Hierarchical fusion: Domain-specific then global integration
"""

class MultiModalFusion(nn.Module):
    def __init__(self, modality_dims):
        super().__init__()
        self.cross_attention = CrossModalAttention(modality_dims)
        self.fusion_network = nn.Sequential(
            nn.Linear(sum(modality_dims.values()), 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256)
        )
    
    def forward(self, **modality_inputs):
        """Fuse multiple data modalities with attention"""
        pass
```

### Hierarchical Constraint Implementation
```python
"""
Enforce GO hierarchy in predictions:
- Soft constraints: Penalty terms in loss function
- Hard constraints: Post-processing to ensure consistency
- Learnable constraints: Neural modules that learn hierarchy

Biological rationale:
- If protein has "kinase activity" (child), it must have "catalytic activity" (parent)
- Violations indicate model confusion or annotation errors
- Hierarchy provides structured inductive bias
"""

def enforce_go_hierarchy(predictions, go_graph):
    """
    Post-process predictions to satisfy GO hierarchy
    If child term is predicted, ensure all parent terms are also predicted
    """
    corrected_predictions = predictions.clone()
    
    for go_term, parents in go_graph.items():
        if go_term in predictions:
            child_score = predictions[go_term]
            for parent in parents:
                if parent in predictions:
                    # Ensure parent score >= child score
                    corrected_predictions[parent] = max(
                        corrected_predictions[parent], 
                        child_score
                    )
    
    return corrected_predictions
```

### Performance Optimization Strategies
```python
"""
Optimization techniques for production deployment:
1. Model quantization: Reduce precision for faster inference
2. Knowledge distillation: Train smaller student models
3. Caching: Store embeddings for common sequences
4. Batching: Process multiple sequences together
5. GPU optimization: Use TensorRT or ONNX Runtime
"""

class OptimizedInference:
    def __init__(self, model_path, device='cuda'):
        # Load quantized model
        self.model = torch.jit.load(model_path)
        self.model.eval()
        
        # Initialize caching
        self.embedding_cache = {}
        self.prediction_cache = {}
    
    @torch.no_grad()
    def predict_batch(self, sequences, batch_size=32):
        """Optimized batch inference with caching"""
        pass
    
    def cache_embeddings(self, sequences):
        """Pre-compute and cache sequence embeddings"""
        pass
```

## Evaluation and Benchmarking Protocol

### Baseline Comparisons
Compare against established methods:
- **DeepGOPlus**: CNN-based approach with GO hierarchy
- **NetGO 3.0**: Network-based function prediction
- **ProtGO**: Transformer-based protein function prediction
- **BLAST + GOA**: Traditional homology-based approach
- **InterProScan**: Domain-based function annotation

### Cross-Validation Strategy
```python
"""
Rigorous evaluation protocol:
1. Temporal split: Train on older annotations, test on newer
2. Species split: Train on model organisms, test on others
3. Sequence similarity split: Ensure no high-identity sequences between splits
4. GO term frequency split: Balance rare and common terms
"""

def create_evaluation_splits(data, split_type='temporal'):
    if split_type == 'temporal':
        # Split by annotation date
        cutoff_date = '2020-01-01'
        train_data = data[data['annotation_date'] < cutoff_date]
        test_data = data[data['annotation_date'] >= cutoff_date]
    
    elif split_type == 'species':
        # Split by taxonomic groups
        model_organisms = ['9606', '10090', '7227', '6239', '559292']  # Human, mouse, fly, worm, yeast
        train_data = data[data['tax_id'].isin(model_organisms)]
        test_data = data[~data['tax_id'].isin(model_organisms)]
    
    return train_data, test_data
```

## Deployment and MLOps Integration

### Model Versioning and Monitoring
```python
"""
Production deployment requirements:
- Model versioning with MLflow or Weights & Biases
- A/B testing framework for model updates
- Performance monitoring and drift detection
- Automated retraining pipelines
- Rollback capabilities for failed deployments
"""

import mlflow
from mlflow.tracking import MlflowClient

class ModelManager:
    def __init__(self):
        self.client = MlflowClient()
    
    def register_model(self, model, metrics, artifacts):
        """Register trained model with metadata"""
        with mlflow.start_run():
            # Log model
            mlflow.pytorch.log_model(model, "model")
            
            # Log metrics
            mlflow.log_metrics(metrics)
            
            # Log artifacts
            for artifact_path, artifact in artifacts.items():
                mlflow.log_artifact(artifact, artifact_path)
            
            # Register for production
            model_uri = mlflow.get_artifact_uri("model")
            mlflow.register_model(model_uri, "ProteinFunctionPredictor")
    
    def deploy_model(self, model_version, environment='staging'):
        """Deploy specific model version to environment"""
        pass
```

### Continuous Integration Pipeline
```yaml
# .github/workflows/ci.yml
name: Protein Function Prediction CI/CD

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install -r requirements-dev.txt
    
    - name: Run tests
      run: |
        pytest tests/ --cov=src --cov-report=xml
    
    - name: Run model validation
      run: |
        python tests/test_model_performance.py
    
    - name: Build Docker image
      run: |
        docker build -t protein-predictor:${{ github.sha }} .
    
    - name: Deploy to staging
      if: github.ref == 'refs/heads/main'
      run: |
        # Deploy to staging environment
        kubectl apply -f k8s/staging/
```

## Success Criteria and Validation

### Performance Benchmarks
- **Fmax Scores**: MF ≥ 0.60, BP ≥ 0.40, CC ≥ 0.70
- **AUPR Scores**: All domains ≥ 0.50
- **Inference Speed**: < 2 seconds per sequence
- **Memory Usage**: < 4GB RAM for inference
- **Model Size**: < 500MB for deployment

### Biological Validation
- **Literature Validation**: Check predictions against recent publications
- **Experimental Validation**: Collaborate with wet-lab researchers
- **Expert Review**: Biologist evaluation of prediction quality
- **Cross-Species Consistency**: Orthologous proteins should have similar functions

## Expected Deliverables

1. **Complete Python Package**: Installable via pip with all dependencies
2. **Trained Models**: Pre-trained weights for immediate use
3. **API Service**: Production-ready FastAPI deployment
4. **Web Interface**: Streamlit dashboard for interactive use
5. **Documentation**: Comprehensive user and developer guides
6. **Benchmarking Results**: Comparison with existing methods
7. **Docker Containers**: Containerized deployment packages
8. **CI/CD Pipeline**: Automated testing and deployment
9. **Research Paper**: Methodology and results documentation
10. **Open Source Release**: GitHub repository with tutorials

This structured prompt provides comprehensive guidance for implementing a state-of-the-art protein function prediction system that combines cutting-edge machine learning with domain-specific biological knowledge, ensuring both high performance and practical utility for the bioinformatics community.