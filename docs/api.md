# AutoPilotX API Reference

## REST Endpoints

### POST /v1/inference
Submit inference request.

**Request:**
```json
{
  "model_id": "llama-7b",
  "inputs": {"text": "Hello world"},
  "priority": "normal",
  "timeout": 30.0
}
```

**Response:**
```json
{
  "request_id": "abc123",
  "outputs": {"generated": "Hello! How can I help?"},
  "latency_ms": 45.2,
  "model_id": "llama-7b",
  "device": "cuda:0"
}
```

### GET /v1/health
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "queue_size": 0,
  "active_tasks": 2,
  "models": ["llama-7b"]
}
```

### GET /v1/metrics
Prometheus metrics endpoint.

Returns metrics in Prometheus text format.

## CLI Commands

### autopilotx serve
Start inference server.

```bash
autopilotx serve --model ./models/llama-7b --port 8000
```

### autopilotx benchmark
Run model benchmarks.

```bash
autopilotx benchmark --model ./models/llama-7b --batch-sizes 1,4,8,16
```

### autopilotx devices
List available GPU devices.

```bash
autopilotx devices
```

### autopilotx config
Show current configuration.

```bash
autopilotx config
```
