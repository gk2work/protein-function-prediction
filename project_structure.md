# Project Structure Overview

```
protein-function-prediction/
├── README.md                           # Project overview and quick start
├── IMPLEMENTATION_PLAN.md              # Detailed 14-week implementation plan
├── STRUCTURED_PROMPT.md                # Comprehensive development prompt
├── requirements.txt                    # Python dependencies
├── requirements-dev.txt                # Development dependencies
├── setup.py                           # Package installation script
├── pyproject.toml                     # Modern Python packaging
├── .gitignore                         # Git ignore patterns
├── .github/                           # GitHub workflows and templates
│   └── workflows/
│       ├── ci.yml                     # Continuous integration
│       ├── deploy.yml                 # Deployment pipeline
│       └── model-training.yml         # Automated model training
├── 
├── src/                               # Core implementation modules
│   ├── __init__.py
│   ├── data_preprocessing.py          # Data collection and cleaning
│   ├── embedding_generator.py         # Feature extraction (ESM2, k-mers, properties)
│   ├── model_architecture.py          # Neural network models
│   ├── training_pipeline.py           # Training loops and optimization
│   ├── evaluation_metrics.py          # CAFA evaluation metrics
│   ├── inference_api.py               # FastAPI production service
│   ├── utils/                         # Utility functions
│   │   ├── __init__.py
│   │   ├── go_utils.py               # Gene Ontology processing
│   │   ├── sequence_utils.py         # Protein sequence utilities
│   │   ├── visualization.py          # Plotting and visualization
│   │   └── config.py                 # Configuration management
│   └── models/                        # Model definitions
│       ├── __init__.py
│       ├── hierarchical_classifier.py # GO-aware classifier
│       ├── multimodal_fusion.py      # Feature fusion networks
│       └── attention_modules.py       # Attention mechanisms
├── 
├── data/                              # Data storage (gitignored except samples)
│   ├── raw/                          # Original downloaded datasets
│   │   ├── uniprot/                  # UniProt sequences
│   │   ├── cafa5/                    # CAFA5 competition data
│   │   ├── go/                       # Gene Ontology files
│   │   └── pdb/                      # Protein structure data
│   ├── processed/                    # Cleaned and preprocessed data
│   │   ├── train.pkl                 # Training dataset
│   │   ├── validation.pkl            # Validation dataset
│   │   ├── test.pkl                  # Test dataset
│   │   └── go_hierarchy.json         # GO term relationships
│   ├── features/                     # Extracted features
│   │   ├── esm2_embeddings/          # ESM2 protein embeddings
│   │   ├── kmer_features/            # K-mer frequency vectors
│   │   └── properties/               # Physicochemical properties
│   └── external/                     # External datasets
│       ├── string_ppi/               # Protein-protein interactions
│       └── interpro/                 # Domain annotations
├── 
├── models/                            # Trained model artifacts
│   ├── checkpoints/                  # Training checkpoints
│   ├── production/                   # Production-ready models
│   │   ├── best_model.pt            # Best performing model
│   │   ├── model_config.json        # Model configuration
│   │   └── preprocessing_params.pkl  # Feature preprocessing parameters
│   └── experiments/                  # Experimental models
│       ├── ablation_studies/        # Ablation experiment results
│       └── hyperparameter_search/   # HPO results
├── 
├── notebooks/                         # Jupyter notebooks for analysis
│   ├── 01_data_exploration.ipynb     # Dataset analysis and visualization
│   ├── 02_feature_analysis.ipynb     # Feature extraction experiments
│   ├── 03_model_development.ipynb    # Model architecture experiments
│   ├── 04_evaluation_analysis.ipynb  # Results analysis and visualization
│   ├── 05_benchmark_comparison.ipynb # Comparison with baselines
│   └── 06_case_studies.ipynb        # Biological case studies
├── 
├── scripts/                           # Utility and automation scripts
│   ├── download_data.py              # Data download automation
│   ├── preprocess_pipeline.py        # Full preprocessing pipeline
│   ├── train_model.py                # Model training script
│   ├── evaluate_model.py             # Model evaluation script
│   ├── benchmark_baselines.py        # Baseline method comparison
│   ├── generate_predictions.py       # Batch prediction script
│   └── deployment/                   # Deployment scripts
│       ├── build_docker.sh          # Docker image building
│       ├── deploy_api.sh            # API deployment
│       └── setup_monitoring.py      # Monitoring setup
├── 
├── tests/                            # Unit and integration tests
│   ├── __init__.py
│   ├── test_data_preprocessing.py    # Data processing tests
│   ├── test_feature_extraction.py   # Feature extraction tests
│   ├── test_model_architecture.py   # Model architecture tests
│   ├── test_training_pipeline.py    # Training pipeline tests
│   ├── test_evaluation_metrics.py   # Evaluation metric tests
│   ├── test_inference_api.py        # API endpoint tests
│   ├── integration/                 # Integration tests
│   │   ├── test_end_to_end.py       # Full pipeline tests
│   │   └── test_model_performance.py # Performance benchmarks
│   └── fixtures/                    # Test data and fixtures
│       ├── sample_sequences.fasta   # Sample protein sequences
│       ├── sample_annotations.gaf   # Sample GO annotations
│       └── test_config.json         # Test configuration
├── 
├── docs/                             # Documentation
│   ├── index.md                     # Documentation home
│   ├── installation.md              # Installation guide
│   ├── quickstart.md                # Quick start tutorial
│   ├── api_reference.md             # API documentation
│   ├── model_architecture.md        # Model design documentation
│   ├── evaluation_protocol.md       # Evaluation methodology
│   ├── deployment_guide.md          # Deployment instructions
│   ├── contributing.md              # Contribution guidelines
│   └── biological_background.md     # Biological context and motivation
├── 
├── deployment/                       # Deployment configurations
│   ├── docker/                      # Docker configurations
│   │   ├── Dockerfile               # Main application container
│   │   ├── Dockerfile.api           # API service container
│   │   ├── Dockerfile.streamlit     # UI container
│   │   └── docker-compose.yml       # Multi-service deployment
│   ├── kubernetes/                  # Kubernetes manifests
│   │   ├── api-deployment.yaml      # API deployment
│   │   ├── api-service.yaml         # API service
│   │   ├── ui-deployment.yaml       # UI deployment
│   │   └── ingress.yaml            # Ingress configuration
│   ├── terraform/                   # Infrastructure as code
│   │   ├── main.tf                 # Main Terraform configuration
│   │   ├── variables.tf            # Variable definitions
│   │   └── outputs.tf              # Output definitions
│   └── monitoring/                  # Monitoring and logging
│       ├── prometheus.yml          # Prometheus configuration
│       ├── grafana-dashboard.json  # Grafana dashboard
│       └── alerting-rules.yml      # Alert rules
├── 
├── configs/                          # Configuration files
│   ├── model_config.yaml            # Model hyperparameters
│   ├── training_config.yaml         # Training configuration
│   ├── data_config.yaml             # Data processing configuration
│   ├── evaluation_config.yaml       # Evaluation settings
│   └── deployment_config.yaml       # Deployment settings
├── 
├── ui/                              # User interface components
│   ├── streamlit_app.py            # Main Streamlit application
│   ├── components/                 # UI components
│   │   ├── sequence_input.py       # Sequence input widget
│   │   ├── prediction_display.py   # Results visualization
│   │   └── go_hierarchy_viz.py     # GO hierarchy visualization
│   ├── static/                     # Static assets
│   │   ├── css/                    # Custom CSS
│   │   ├── js/                     # JavaScript files
│   │   └── images/                 # Images and icons
│   └── templates/                  # HTML templates
│       ├── index.html              # Main page template
│       └── results.html            # Results page template
├── 
├── experiments/                      # Experimental results and logs
│   ├── mlflow_runs/                # MLflow experiment tracking
│   ├── wandb_logs/                 # Weights & Biases logs
│   ├── tensorboard_logs/           # TensorBoard logs
│   ├── ablation_studies/           # Ablation study results
│   ├── hyperparameter_optimization/ # HPO results
│   └── benchmark_results/          # Benchmark comparison results
├── 
└── tools/                           # Development and analysis tools
    ├── data_analysis/              # Data analysis scripts
    │   ├── sequence_statistics.py  # Sequence analysis
    │   ├── go_term_analysis.py     # GO term statistics
    │   └── dataset_comparison.py   # Dataset comparison tools
    ├── model_analysis/             # Model analysis tools
    │   ├── attention_visualization.py # Attention weight visualization
    │   ├── feature_importance.py   # Feature importance analysis
    │   └── prediction_analysis.py  # Prediction quality analysis
    └── benchmarking/               # Benchmarking utilities
        ├── baseline_implementations/ # Baseline method implementations
        ├── performance_profiling.py # Performance profiling
        └── comparison_metrics.py   # Comparison metric calculations
```

## Key Directory Purposes

### `/src/` - Core Implementation
Contains the main implementation modules following the structured prompt requirements. Each module has clear responsibilities and interfaces.

### `/data/` - Data Management
Organized data storage with clear separation between raw, processed, and feature data. Most contents are gitignored except for sample files.

### `/models/` - Model Artifacts
Stores trained models, checkpoints, and associated metadata. Includes both experimental and production-ready models.

### `/notebooks/` - Analysis and Exploration
Jupyter notebooks for interactive development, analysis, and visualization. Numbered for logical progression.

### `/scripts/` - Automation
Standalone scripts for common tasks like data download, training, evaluation, and deployment.

### `/tests/` - Quality Assurance
Comprehensive test suite including unit tests, integration tests, and performance benchmarks.

### `/docs/` - Documentation
Complete documentation covering installation, usage, API reference, and biological background.

### `/deployment/` - Production Deployment
All deployment-related configurations including Docker, Kubernetes, and infrastructure as code.

### `/ui/` - User Interface
Streamlit-based web interface for interactive protein function prediction.

### `/experiments/` - Experiment Tracking
Results from model training, hyperparameter optimization, and ablation studies.

### `/tools/` - Development Tools
Utility scripts for analysis, benchmarking, and model interpretation.

## File Naming Conventions

- **Python modules**: `snake_case.py`
- **Configuration files**: `descriptive_name_config.yaml`
- **Documentation**: `descriptive_name.md`
- **Notebooks**: `##_descriptive_name.ipynb` (numbered for order)
- **Scripts**: `action_description.py`
- **Tests**: `test_module_name.py`

## Data Flow

1. **Raw Data** → `/data/raw/` (downloaded datasets)
2. **Preprocessing** → `/data/processed/` (cleaned datasets)
3. **Feature Extraction** → `/data/features/` (embeddings and features)
4. **Model Training** → `/models/` (trained model artifacts)
5. **Evaluation** → `/experiments/` (results and metrics)
6. **Deployment** → Production API and UI

This structure supports the complete development lifecycle from research to production deployment while maintaining clear separation of concerns and reproducibility.