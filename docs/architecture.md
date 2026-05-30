# AutoPilotX Architecture Guide

## Overview

AutoPilotX is designed as a layered system for autonomous AI inference:

```
┌─────────────────────────────────────────────────────────────┐
│                      API Layer                              │
│              (FastAPI REST + Click CLI)                     │
├─────────────────────────────────────────────────────────────┤
│                   Orchestration Layer                        │
│    Scheduler │ Health │ Metrics │ Alerts │ Auto-Scaler     │
├─────────────────────────────────────────────────────────────┤
│                   Optimization Layer                         │
│   Quantize │ Auto-Tune │ Cache │ Load Balancer │ Breaker   │
├─────────────────────────────────────────────────────────────┤
│                      Core Layer                              │
│    Engine │ Loader │ Batcher │ Memory │ GPU Detector        │
└─────────────────────────────────────────────────────────────┘
```

## Core Components

### Inference Engine
- Async task queue with priority scheduling
- Worker pool with configurable concurrency
- Result caching with TTL

### Model Loader
- Auto-detection of model format (PyTorch, ONNX)
- Registry for managing multiple models
- Hot-swapping support

### Batch Processor
- Dynamic batch sizing based on load
- Automatic padding for optimal GPU utilization
- Configurable wait times

### Memory Manager
- Pool-based GPU memory allocation
- Fragmentation-aware block merging
- Multi-device support

## Optimization Layer

### Quantization Engine
Supports multiple precision levels:
- FP32 (baseline)
- FP16/BF16 (2x speedup, minimal accuracy loss)
- INT8 (4x speedup, requires calibration)

### Auto-Tuner
- Random search over configuration space
- Pareto-optimal configuration selection
- Benchmarking against latency/memory tradeoffs

### Cache System
- LRU eviction with TTL expiry
- Deterministic cache key computation
- Hit rate monitoring

### Load Balancer
Multiple strategies:
- Round Robin
- Weighted Random
- Least Loaded (default)

### Circuit Breaker
Three states:
- CLOSED: Normal operation
- OPEN: Rejecting requests after failures
- HALF_OPEN: Testing recovery

## Orchestration Layer

### Task Scheduler
- Priority-based scheduling (CRITICAL > HIGH > NORMAL > LOW)
- Deadline awareness
- Automatic retry with backoff

### Health Monitor
- Configurable health checks
- Component-level status tracking
- Status change callbacks

### Metrics Collector
Prometheus-compatible metrics:
- Counters (monotonic)
- Gauges (bidirectional)
- Histograms (distributions)

### Alert Manager
- Rule-based alerting
- Webhook integration
- Cooldown periods

### Auto-Scaler
- Queue depth monitoring
- Dynamic replica management
- Cooldown periods to prevent thrashing

## Deployment

### Docker
```bash
docker build -t autopilotx .
docker run --device=/dev/kfd --device=/dev/dri autopilotx
```

### Kubernetes
See `k8s/` directory for deployment manifests.

## Configuration

Configuration priority:
1. Environment variables (highest)
2. Config file (YAML)
3. Defaults (lowest)
