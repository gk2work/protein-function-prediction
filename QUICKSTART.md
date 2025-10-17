# Quick Start Guide

Get started with the Protein Function Prediction system in minutes!

## Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended, but CPU works too)
- 16GB+ RAM
- 50GB+ free disk space

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/gk2work/protein-function-prediction.git
cd protein-function-prediction
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For development:

```bash
pip install -r requirements-dev.txt
```

### 4. Install Package

```bash
pip install -e .
```

## Quick Test with Sample Data

### Step 1: Download Sample Data

```bash
python scripts/download_data.py --sample --go-ontology
```

This creates:

- `data/raw/sample/sample_proteins.fasta` - Sample protein sequences
- `data/raw/sample/sample_annotations.gaf` - Sample GO annotations
- `data/raw/go/go-basic.obo` - GO ontology

### Step 2: Preprocess Data

**Using wrapper script (Recommended):**

```bash
python scripts/preprocess_data.py \
  --uniprot data/raw/sample/sample_proteins.fasta \
  --gaf data/raw/sample/sample_annotations.gaf \
  --obo data/raw/go/go-basic.obo \
  --output data/processed/
```

**Or using module syntax:**

```bash
python -m src.data_preprocessing \
  --uniprot data/raw/sample/sample_proteins.fasta \
  --gaf data/raw/sample/sample_annotations.gaf \
  --obo data/raw/go/go-basic.obo \
  --output data/processed/
```

**⚠️ Important:** Never run with `python src/data_preprocessing.py` - it will fail with import errors!

Output:

- `data/processed/train.pkl`
- `data/processed/val.pkl`
- `data/processed/test.pkl`
- `data/processed/go_hierarchy.json`
- `data/processed/statistics.json`

### Step 3: Generate Features

**Using wrapper script (Recommended):**

```bash
# Training features
python scripts/generate_embeddings.py \
  --input data/processed/train.pkl \
  --output data/features/train_features.pkl \
  --batch-size 2 \
  --device cpu

# Validation features (if you have validation data)
python scripts/generate_embeddings.py \
  --input data/processed/val.pkl \
  --output data/features/val_features.pkl \
  --batch-size 2 \
  --device cpu
```

**Or using module syntax:**

```bash
python -m src.embedding_generator \
  --input data/processed/train.pkl \
  --output data/features/train_features.pkl \
  --batch-size 2 \
  --device cpu
```

**Note:** This step downloads ESM2 model (~2.5GB) on first run. Use `--device cuda` if you have a GPU.

### Step 4: Train Model

**Using wrapper script (Recommended):**

```bash
python scripts/train_model.py \
  --train-features data/features/train_features.pkl \
  --val-features data/features/train_features.pkl \
  --go-graph data/processed/go_hierarchy.json \
  --output models/experiment_1/ \
  --batch-size 2 \
  --num-epochs 5 \
  --device cpu
```

**Or using module syntax:**

```bash
python -m src.training_pipeline \
  --train-features data/features/train_features.pkl \
  --val-features data/features/train_features.pkl \
  --go-graph data/processed/go_hierarchy.json \
  --output models/experiment_1/ \
  --batch-size 2 \
  --num-epochs 5 \
  --device cpu
```

Training outputs:

- `models/experiment_1/best_model.pt` - Best model checkpoint
- `models/experiment_1/training_history.json` - Training metrics
- `models/experiment_1/checkpoint_epoch_*.pt` - Periodic checkpoints

### Step 5: Run Inference API

**Using wrapper script (Recommended):**

```bash
python scripts/run_api.py --host 0.0.0.0 --port 8000
```

**Or using uvicorn directly:**

```bash
uvicorn src.inference_api:app --host 0.0.0.0 --port 8000 --reload
```

API will be available at: http://localhost:8000

Test the API:

```bash
curl http://localhost:8000/health
```

Interactive API docs: http://localhost:8000/docs

### Step 6: Launch Web Interface

In a new terminal:

**Using wrapper script (Recommended):**

```bash
python scripts/run_ui.py
```

**Or using streamlit directly:**

```bash
streamlit run ui/streamlit_app.py
```

Web interface will open at: http://localhost:8501

## Full Dataset Training

For production-quality models, use full datasets:

### 1. Download Full Data

```bash
# Download UniProt Swiss-Prot (~500MB compressed)
python scripts/download_data.py --uniprot

# Download GO annotations (~200MB compressed)
python scripts/download_data.py --go-annotations --organism all

# Download GO ontology
python scripts/download_data.py --go-ontology
```

Or download all at once:

```bash
python scripts/download_data.py --all
```

### 2. Preprocess Full Dataset

```bash
python src/data_preprocessing.py \
  --uniprot data/raw/uniprot/uniprot_sprot.fasta \
  --gaf data/raw/go/go_annotations_all.gaf \
  --obo data/raw/go/go-basic.obo \
  --output data/processed/
```

### 3. Generate Features (Batch Processing)

```bash
# Process in batches to manage memory
for split in train val test; do
  python src/embedding_generator.py \
    --input data/processed/${split}.pkl \
    --output data/features/${split}_features.pkl \
    --batch-size 8 \
    --device cuda
done
```

### 4. Train Production Model

```bash
python src/training_pipeline.py \
  --train-features data/features/train_features.pkl \
  --val-features data/features/val_features.pkl \
  --go-graph data/processed/go_hierarchy.json \
  --output models/production/ \
  --config configs/model_config.yaml \
  --batch-size 32 \
  --device cuda
```

Expected training time: 12-24 hours on modern GPU

## Docker Deployment

### Build and Run with Docker Compose

```bash
cd deployment/docker
docker-compose up -d
```

Services:

- API: http://localhost:8000
- UI: http://localhost:8501
- Redis: localhost:6379

### Stop Services

```bash
docker-compose down
```

## API Usage Examples

### Python

```python
import requests

# Predict function
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
        "confidence_threshold": 0.5,
        "top_k": 10
    }
)

result = response.json()
print(f"Predictions: {result['predictions']}")
```

### cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
    "confidence_threshold": 0.5,
    "top_k": 10
  }'
```

## Configuration

Edit `configs/model_config.yaml` to customize:

- Model architecture (dimensions, layers)
- Training hyperparameters (learning rate, batch size)
- Data processing parameters
- Evaluation metrics

## Common Issues

### Import Error: "attempted relative import with no known parent package"

**Problem:** Running files directly like `python src/filename.py` causes import errors.

**Why:** The `src` modules use relative imports (e.g., `from .utils.config import Config`). When you run a file directly, Python doesn't treat it as part of a package, so relative imports fail.

**Solutions:**

1. **Use wrapper scripts (Recommended):**

   ```bash
   python scripts/preprocess_data.py
   python scripts/generate_embeddings.py
   python scripts/train_model.py
   python scripts/run_api.py
   python scripts/run_ui.py
   ```

2. **Use module syntax:**

   ```bash
   python -m src.data_preprocessing
   python -m src.embedding_generator
   python -m src.training_pipeline
   ```

3. **Never do this:**
   ```bash
   python src/data_preprocessing.py  # ❌ WRONG - Will fail!
   python src/embedding_generator.py  # ❌ WRONG - Will fail!
   ```

## Troubleshooting

### Out of Memory (OOM)

**Solution:** Reduce batch size

```bash
python src/training_pipeline.py --batch-size 8  # or lower
```

### CUDA Not Available

**Solution:** Use CPU (slower)

```bash
python src/training_pipeline.py --device cpu
```

### ESM2 Model Download Fails

**Solution:** Download manually

```bash
python -c "from transformers import EsmModel; EsmModel.from_pretrained('facebook/esm2_t33_650M_UR50D')"
```

### API Connection Refused

**Solution:** Check if API is running

```bash
curl http://localhost:8000/health
```

## Performance Benchmarks

### Sample Data (3 proteins)

- Preprocessing: ~1 minute
- Feature extraction: ~2 minutes (GPU) / ~10 minutes (CPU)
- Training: ~5 minutes (10 epochs)
- Inference: <2 seconds per protein

### Full Dataset (~500K proteins)

- Preprocessing: ~2 hours
- Feature extraction: ~24 hours (GPU) / ~7 days (CPU)
- Training: ~12-24 hours (100 epochs, GPU)
- Inference: <2 seconds per protein

## Next Steps

1. **Evaluate Model**: Run evaluation on test set

   ```bash
   python src/evaluation_metrics.py \
     --predictions models/experiment_1/test_predictions.pkl \
     --targets data/processed/test.pkl \
     --go-graph data/processed/go_hierarchy.json \
     --output results/evaluation_report.json
   ```

2. **Fine-tune**: Adjust hyperparameters in `configs/model_config.yaml`

3. **Deploy**: Use Docker Compose for production deployment

4. **Integrate**: Use API in your bioinformatics pipeline

## Resources

- **Documentation**: See `docs/` directory
- **Examples**: See `notebooks/` directory
- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{protein_function_prediction,
  title={Protein Function Prediction System},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/protein-function-prediction}
}
```

## License

MIT License - see LICENSE file for details

## Support

For questions or issues:

- Open a GitHub issue
- Check documentation in `docs/`
- Review example notebooks in `notebooks/`
