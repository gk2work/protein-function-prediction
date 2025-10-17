# Setup Guide

## Quick Start

Follow these steps to get your project running:

### 1. Install the Package

First, install the project in development mode:

```bash
pip install -e .
```

This makes the `src` module importable throughout your project.

### 2. Configure Environment Variables

Edit the `.env` file and replace `<db_password>` with your actual MongoDB password:

```bash
MONGODB_URI=mongodb+srv://gkt2work:YOUR_ACTUAL_PASSWORD@cluster0.akrce9x.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0
```

### 3. Run the Installation Test

After installing, run the test again:

```bash
python scripts/test_installation.py
```

All tests should now pass (except CUDA if you don't have a GPU).

### 4. Access MongoDB Configuration in Code

The MongoDB connection string is now available through the config:

```python
from src.utils.config import Config

config = Config()
mongodb_uri = config.database.mongodb_uri
db_name = config.database.mongodb_db_name
```

## Environment Variables

The following environment variables are available in `.env`:

- `MONGODB_URI`: Your MongoDB connection string
- `MONGODB_DB_NAME`: Database name (default: protein_function_prediction)
- `API_HOST`: API host (default: 0.0.0.0)
- `API_PORT`: API port (default: 8000)
- `MODEL_PATH`: Path to model file (default: models/best_model.pt)
- `DEVICE`: Device to use (cuda or cpu)

## Security Note

The `.env` file is already in `.gitignore`, so your credentials won't be committed to git. Keep `.env.example` as a template for other developers.
