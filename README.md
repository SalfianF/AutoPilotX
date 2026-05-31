[![CI](https://github.com/SalfianF/AutoPilotX/actions/workflows/ci.yml/badge.svg)](https://github.com/SalfianF/AutoPilotX/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

# 🚀 AutoPilotX

**Autonomous AI Inference Engine with Self-Optimizing GPU Workloads**

AutoPilotX is an open-source autonomous AI deployment platform featuring self-healing inference pipelines, auto-scaling GPU orchestration, and intelligent workload balancing for AMD ROCm and NVIDIA CUDA accelerators.

## Features

- 🔄 **Self-Healing Pipelines** — Automatic failure detection and recovery
- 📈 **Auto-Scaling** — Dynamic GPU allocation based on queue depth  
- ⚡ **Smart Quantization** — INT8/FP16 with minimal accuracy loss
- 🎯 **Load Balancing** — Weighted routing across GPU devices
- 📊 **Real-time Metrics** — Prometheus-compatible monitoring
- 🛡️ **Circuit Breaker** — Fault tolerance for production workloads

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AutoPilotX Core                          │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│ Inference│ Model    │ Batch    │ Memory   │ GPU            │
│ Engine   │ Loader   │ Processor│ Manager  │ Detector       │
├──────────┴──────────┴──────────┴──────────┴────────────────┤
│                    Optimization Layer                       │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│Quantize  │Auto-Tune │ Cache    │Load Bal. │ Circuit Breaker│
├──────────┴──────────┴──────────┴──────────┴────────────────┤
│                   Orchestration Layer                       │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│ Scheduler│ Health   │ Metrics  │ Alerts   │ Auto-Scaler    │
├──────────┴──────────┴──────────┴──────────┴────────────────┤
│                    API & CLI Layer                          │
├────────────────────────┬───────────────────────────────────┤
│     REST API (FastAPI) │         CLI (click)               │
└────────────────────────┴───────────────────────────────────┘
```

## Quick Start

```bash
# Install
pip install autopilotx

# Run inference server
autopilotx serve --model ./models/llama-7b --port 8000

# Benchmark
autopilotx benchmark --model ./models/llama-7b --batch-sizes 1,4,8,16
```

## Docker

```bash
docker build -t autopilotx .
docker run --device=/dev/kfd --device=/dev/dri -p 8000:8000 autopilotx
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- ROCm 5.7+ (AMD) or CUDA 12+ (NVIDIA)

## License

MIT License — see [LICENSE](LICENSE)

---

Built for the AMD AI Developer Program
