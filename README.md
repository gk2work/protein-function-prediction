# Protein Function Prediction System (CAFA5-Style)

A comprehensive bioinformatics machine learning pipeline for predicting Gene Ontology (GO) terms from protein amino acid sequences, inspired by CAFA5 competition winners.

## Project Overview

This system combines modern protein language models (PLMs) with hierarchical multi-label classification to predict protein functions across three GO domains:
- **Molecular Function (MF)**: What the protein does
- **Biological Process (BP)**: Which biological processes the protein participates in  
- **Cellular Component (CC)**: Where the protein is located in the cell

## Key Features

- Multi-modal feature extraction (ESM2 embeddings, k-mers, physicochemical properties)
- Hierarchical GO-aware neural networks
- CAFA evaluation metrics (Fmax, AUPR, Smin)
- Production-ready API deployment
- Comprehensive benchmarking against state-of-the-art methods

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/protein-function-prediction.git
cd protein-function-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Test installation
python scripts/test_installation.py
```

### Quick Demo with Sample Data

```bash
# 1. Download sample data
python scripts/download_data.py --sample --go-ontology

# 2. Preprocess
python src/data_preprocessing.py \
  --uniprot data/raw/sample/sample_proteins.fasta \
  --gaf data/raw/sample/sample_annotations.gaf \
  --obo data/raw/go/go-basic.obo \
  --output data/processed/

# 3. Generate features
python src/embedding_generator.py \
  --input data/processed/train.pkl \
  --output data/features/train_features.pkl

# 4. Train model
python src/training_pipeline.py \
  --train-features data/features/train_features.pkl \
  --val-features data/features/val_features.pkl \
  --go-graph data/processed/go_hierarchy.json \
  --output models/experiment_1/

# 5. Run API
python src/inference_api.py \
  --model-path models/experiment_1/best_model.pt \
  --config-path configs/model_config.yaml \
  --go-graph-path data/processed/go_hierarchy.json

# 6. Launch UI (in new terminal)
streamlit run ui/streamlit_app.py
```

### Docker Deployment

```bash
cd deployment/docker
docker-compose up -d
```

Access:
- **API**: http://localhost:8000
- **Web UI**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

See [QUICKSTART.md](QUICKSTART.md) for detailed instructions.

## Project Structure

```
protein-function-prediction/
├── src/                    # Core implementation modules
├── data/                   # Raw and processed datasets
├── models/                 # Trained model artifacts
├── notebooks/              # Jupyter notebooks for analysis
├── scripts/                # Utility scripts
├── tests/                  # Unit tests
├── docs/                   # Documentation
└── deployment/             # Docker and deployment configs
```

## Implementation Phases

1. **Data Collection & Preprocessing** - UniProt, CAFA5, GO annotations
2. **Feature Extraction** - ESM2 embeddings, k-mers, properties
3. **Model Development** - Hierarchical multi-label classifier
4. **Multi-Source Integration** - Textual, structural, network data
5. **Evaluation & Benchmarking** - CAFA metrics, ablation studies
6. **Deployment** - API, UI, containerization
7. **Documentation & Automation** - MLOps pipeline

## Citation

If you use this work, please cite the relevant CAFA5 papers and this repository.