# API Documentation

Complete REST API documentation for the Protein Function Prediction service.

## Base URL

```
http://localhost:8000
```

## Authentication

Currently no authentication required. For production, implement API keys or OAuth2.

## Endpoints

### 1. Health Check

Check if the API is running and model is loaded.

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda"
}
```

**Status Codes:**
- `200 OK`: Service is healthy

---

### 2. Root

Get API information.

**Endpoint:** `GET /`

**Response:**
```json
{
  "message": "Protein Function Prediction API",
  "version": "1.0.0",
  "status": "running",
  "model_loaded": true
}
```

---

### 3. Model Information

Get detailed model information.

**Endpoint:** `GET /model/info`

**Response:**
```json
{
  "model_version": "1.0.0",
  "model_type": "HierarchicalGOPredictor",
  "num_parameters": 15234567,
  "go_terms": {
    "MF": 500,
    "BP": 1000,
    "CC": 300
  },
  "last_updated": "2024-01-01"
}
```

**Status Codes:**
- `200 OK`: Success
- `503 Service Unavailable`: Model not loaded

---

### 4. Single Prediction

Predict GO terms for a single protein sequence.

**Endpoint:** `POST /predict`

**Request Body:**
```json
{
  "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
  "protein_id": "P12345",
  "confidence_threshold": 0.5,
  "include_hierarchy": true,
  "top_k": 10
}
```

**Parameters:**
- `sequence` (required): Amino acid sequence (string)
- `protein_id` (optional): Protein identifier (string)
- `confidence_threshold` (optional): Minimum confidence (0.0-1.0, default: 0.5)
- `include_hierarchy` (optional): Include parent GO terms (boolean, default: true)
- `top_k` (optional): Maximum predictions per domain (1-100, default: null)

**Response:**
```json
{
  "protein_id": "P12345",
  "sequence_length": 300,
  "predictions": {
    "MF": [
      {
        "go_id": "GO:0003824",
        "go_name": "catalytic activity",
        "namespace": "MF",
        "confidence": 0.95,
        "parents": ["GO:0003674"]
      },
      {
        "go_id": "GO:0016301",
        "go_name": "kinase activity",
        "namespace": "MF",
        "confidence": 0.87,
        "parents": ["GO:0016773", "GO:0003824"]
      }
    ],
    "BP": [
      {
        "go_id": "GO:0006468",
        "go_name": "protein phosphorylation",
        "namespace": "BP",
        "confidence": 0.82,
        "parents": ["GO:0016310"]
      }
    ],
    "CC": [
      {
        "go_id": "GO:0005737",
        "go_name": "cytoplasm",
        "namespace": "CC",
        "confidence": 0.78,
        "parents": ["GO:0005622"]
      }
    ]
  },
  "processing_time": 1.23,
  "model_version": "1.0.0"
}
```

**Status Codes:**
- `200 OK`: Success
- `400 Bad Request`: Invalid sequence or parameters
- `500 Internal Server Error`: Prediction failed
- `503 Service Unavailable`: Model not loaded

**Validation Rules:**
- Sequence must be 10-5000 amino acids
- Only standard amino acids (ACDEFGHIKLMNPQRSTVWY)
- Confidence threshold: 0.0-1.0
- Top K: 1-100

---

### 5. Batch Prediction

Predict GO terms for multiple protein sequences.

**Endpoint:** `POST /predict/batch`

**Request Body:**
```json
{
  "sequences": [
    {
      "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
      "protein_id": "P12345",
      "confidence_threshold": 0.5,
      "top_k": 10
    },
    {
      "sequence": "MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL",
      "protein_id": "P67890",
      "confidence_threshold": 0.6,
      "top_k": 5
    }
  ]
}
```

**Parameters:**
- `sequences` (required): Array of sequence objects (max 100)

**Response:**
```json
{
  "results": [
    {
      "protein_id": "P12345",
      "sequence_length": 300,
      "predictions": { ... },
      "processing_time": 1.23,
      "model_version": "1.0.0"
    },
    {
      "protein_id": "P67890",
      "sequence_length": 250,
      "predictions": { ... },
      "processing_time": 1.15,
      "model_version": "1.0.0"
    }
  ],
  "total_processing_time": 2.38
}
```

**Status Codes:**
- `200 OK`: Success (even if some predictions fail)
- `400 Bad Request`: Invalid request format
- `503 Service Unavailable`: Model not loaded

**Notes:**
- Failed predictions are skipped, not returned in results
- Maximum 100 sequences per batch
- Processing is sequential (not parallel)

---

### 6. Reload Model

Reload the model from disk (admin endpoint).

**Endpoint:** `POST /model/reload`

**Response:**
```json
{
  "message": "Model reload initiated"
}
```

**Status Codes:**
- `200 OK`: Reload initiated

**Notes:**
- Reloading happens in background
- API remains available during reload
- Use for updating model without restarting service

---

## Error Responses

All error responses follow this format:

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Errors

**400 Bad Request**
```json
{
  "detail": "Invalid amino acid sequence"
}
```

**500 Internal Server Error**
```json
{
  "detail": "Prediction failed: CUDA out of memory"
}
```

**503 Service Unavailable**
```json
{
  "detail": "Model not loaded"
}
```

---

## Rate Limiting

Currently no rate limiting. For production:
- Implement rate limiting (e.g., 100 requests/minute)
- Use Redis for distributed rate limiting
- Return `429 Too Many Requests` when exceeded

---

## Examples

### Python

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
        "confidence_threshold": 0.5,
        "top_k": 10
    }
)

if response.status_code == 200:
    result = response.json()
    print(f"Predictions: {result['predictions']}")
else:
    print(f"Error: {response.json()['detail']}")
```

### cURL

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
    "confidence_threshold": 0.5,
    "top_k": 10
  }'

# Model info
curl http://localhost:8000/model/info
```

### JavaScript

```javascript
// Single prediction
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    sequence: 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL',
    confidence_threshold: 0.5,
    top_k: 10
  })
})
.then(response => response.json())
.then(data => console.log(data))
.catch(error => console.error('Error:', error));
```

### R

```r
library(httr)
library(jsonlite)

# Single prediction
response <- POST(
  "http://localhost:8000/predict",
  body = list(
    sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
    confidence_threshold = 0.5,
    top_k = 10
  ),
  encode = "json"
)

result <- content(response)
print(result$predictions)
```

---

## Interactive Documentation

FastAPI provides automatic interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

These interfaces allow you to:
- View all endpoints
- See request/response schemas
- Test API calls directly
- Download OpenAPI specification

---

## Performance

### Latency
- Single prediction: 1-3 seconds
- Batch prediction: 1-3 seconds per sequence
- Model loading: 5-10 seconds (on startup)

### Throughput
- Sequential: ~30-60 sequences/minute
- With batching: ~100+ sequences/minute

### Optimization Tips
1. Use batch endpoint for multiple sequences
2. Adjust `top_k` to reduce response size
3. Increase `confidence_threshold` for fewer predictions
4. Use GPU for faster inference
5. Implement caching for repeated sequences

---

## Monitoring

### Health Checks

```bash
# Check API health
curl http://localhost:8000/health

# Check model status
curl http://localhost:8000/model/info
```

### Logging

Logs are written to stdout. In Docker:

```bash
docker logs protein-api
```

### Metrics (Future)

Planned metrics:
- Request count
- Response time
- Error rate
- Model inference time
- Cache hit rate

---

## Security Considerations

### Current Implementation
- No authentication
- No rate limiting
- CORS enabled for all origins

### Production Recommendations
1. **Authentication**: Implement API keys or OAuth2
2. **Rate Limiting**: Use Redis-based rate limiting
3. **CORS**: Restrict to specific origins
4. **HTTPS**: Use TLS/SSL certificates
5. **Input Validation**: Already implemented
6. **Logging**: Add request logging
7. **Monitoring**: Add Prometheus metrics

---

## Deployment

### Docker

```bash
# Build
docker build -t protein-api -f deployment/docker/Dockerfile .

# Run
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/data:/app/data:ro \
  protein-api
```

### Docker Compose

```bash
cd deployment/docker
docker-compose up -d
```

### Environment Variables

- `MODEL_PATH`: Path to model file
- `CONFIG_PATH`: Path to config file
- `GO_GRAPH_PATH`: Path to GO hierarchy file
- `LOG_LEVEL`: Logging level (INFO, DEBUG, WARNING)

---

## Troubleshooting

### Model Not Loading

**Problem**: `503 Service Unavailable: Model not loaded`

**Solutions:**
1. Check model file exists
2. Verify file paths in environment variables
3. Check logs for loading errors
4. Ensure sufficient memory

### Slow Predictions

**Problem**: Predictions taking >5 seconds

**Solutions:**
1. Use GPU instead of CPU
2. Reduce batch size
3. Check system resources
4. Optimize model (quantization)

### Out of Memory

**Problem**: CUDA out of memory errors

**Solutions:**
1. Reduce batch size
2. Use CPU inference
3. Upgrade GPU
4. Clear GPU cache

---

## Support

For issues or questions:
- Check logs: `docker logs protein-api`
- Review error messages
- Test with sample data
- Open GitHub issue

---

## Changelog

### Version 1.0.0 (2024-01-01)
- Initial release
- Single and batch prediction
- Health checks
- Model information endpoint
- Interactive documentation
