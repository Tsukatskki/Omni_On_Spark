# vLLM DGX Spark Cluster - Large Language Model Deployment & Benchmarking

A comprehensive suite for deploying, testing, and benchmarking vLLM (Large Language Model framework) on NVIDIA DGX hardware with focus on single-node and multi-node cluster configurations. Optimized for Qwen3-Omni multimodal models and throughput analysis.

## 📋 Project Overview

This project provides:

- **Single-node and multi-node deployment** of vLLM using Docker Compose
- **Multimodal model testing** (text, images, audio, video)
- **Qwen3-Omni compatibility patches** for transformers integration
- **Throughput benchmarking** with concurrent request testing
- **Performance analysis** and visualization tools
- **Nsight Compute (NCU) profiling** for GPU performance analysis

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.8+
- NVIDIA GPU with CUDA support
- Optional: Nsight Compute for profiling

### Single-Node Deployment

1. **Configure environment** (optional):
   ```bash
   cp config.env config.local.env
   # Edit config.local.env with your settings
   ```

2. **Start the service**:
   ```bash
   bash start_single.sh
   ```

3. **Test the API**:
   ```bash
   curl http://localhost:8000/v1/models
   curl -X POST http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"openai/gpt-oss-20b", "messages": [{"role":"user", "content":"Hello!"}]}'
   ```

4. **Stop the service**:
   ```bash
   bash stop_single.sh
   ```

## 📁 Project Structure

```
vLLM/
├── README.md                  # This file
├── config.env                 # Default configuration (version-controlled)
├── config.local.env          # Local overrides (gitignored)
├── start_single.sh           # Start single-node vLLM deployment
├── stop_single.sh            # Stop vLLM container
├── docker-compose.yml        # Docker compose configuration
├── Dockerfile.ncu            # Docker image with Nsight Compute
│
├── test_service.sh           # Comprehensive service functionality tests
├── test_multimodal.py        # Multimodal (image/audio/video) testing
│
├── graph.py                  # Throughput benchmarking tool
├── analysis.py               # Benchmark analysis & visualization
│
├── patch_qwen3omni.py       # vLLM patcher for Qwen3-Omni support
│
└── tests/                    # Test suite directory
    └── ...
```

## 🔧 Configuration

### config.env Structure

**Model Settings**:
- `MODEL`: HuggingFace model ID (default: `openai/gpt-oss-20b`)
- `TENSOR_PARALLEL`: Tensor parallelism factor (default: 1)
- `MAX_MODEL_LEN`: Maximum context length in tokens (default: 8192)
- `GPU_MEMORY_UTIL`: GPU memory utilization for KV cache (default: 0.90)

**Docker Settings**:
- `VLLM_IMAGE`: vLLM Docker image URI
- `CONTAINER_NAME`: Container name prefix
- `SHM_SIZE`: Shared memory size for GPU communication (default: 16g)

**Storage**:
- `HF_CACHE`: HuggingFace model cache directory (default: `/raid/hf-cache`)
- `HF_TOKEN`: HuggingFace API token (required for gated models)

**Profiling**:
- `ENABLE_NCU`: Enable Nsight Compute profiling (true/false)
- `NCU_HOST_OUT_DIR`: Host output directory for .ncu-rep files
- `NCU_CONT_OUT_DIR`: Container mount point for NCU reports

See `config.env` for complete documentation.

## 🧪 Testing

### 1. Service Health Check & Functionality Tests

Run comprehensive tests covering math reasoning, code generation, Chinese understanding, etc:

```bash
bash test_service.sh
```

Tests included:
- Health endpoint checks
- Model listing
- Math reasoning (addition, algebra, calculus)
- Code generation (Python, SQL)
- Chinese understanding & generation
- Long context handling
- Streaming output
- Multi-turn conversations
- Audio reasoning

### 2. Multimodal Testing (Image, Audio, Video)

Test image understanding, OCR, audio ASR, video analysis, and mixed modality:

```bash
python test_multimodal.py
```

Features:
- Image understanding and OCR
- Audio speech recognition (ASR) and sound analysis
- Video frame analysis
- Mixed multimodal requests
- JSON-based test assertions

### 3. Throughput Benchmarking

Measure throughput with varying concurrency levels:

```bash
python graph.py
```

Outputs:
- `throughput_benchmark.xlsx`: Raw benchmark data
- Excel sheet with metrics per worker count:
  - Total Throughput (tokens/s)
  - Average Throughput per Worker (tokens/s)
  - Average First Token Time (ms)

### 4. Benchmark Analysis & Visualization

Analyze and visualize benchmark results:

```bash
python analysis.py
```

Generates:
- `benchmark_analysis.png`: 6-panel visualization including:
  - Total throughput vs worker count
  - Average throughput per worker
  - First token latency trends
  - Scaling efficiency (gain/loss ratio)
  - Correlation matrix heatmap
  - Distribution analysis (box plots)

## 📊 Performance Profiling

### Nsight Compute (NCU) Profiling

Enable GPU-level profiling to analyze memory bandwidth, kernel efficiency, etc:

```bash
# In config.local.env:
ENABLE_NCU=true

# Start with profiling
bash start_single.sh

# Or run NCU directly for specific test
bash ncu.sh
```

**Metrics collected** (configurable):
- DRAM bytes read/written
- GPU compute utilization
- Memory hierarchy behavior

Reports are saved to `NCU_HOST_OUT_DIR` (default: `/tmp/ncu_vllm_reports`)

## 🔨 Key Scripts

### start_single.sh
Deploys a single-node vLLM instance:
- Loads configuration from `config.env` or `config.local.env`
- Pulls Docker image (can skip with `--skip-pull`)
- Starts Docker container via compose
- Waits for health endpoint to become available
- Provides API endpoint and next steps

Usage:
```bash
bash start_single.sh [--skip-pull] [-h|--help]
```

### stop_single.sh
Gracefully stops the vLLM container and cleanup.

### graph.py
Async benchmarking tool that:
- Sends concurrent requests to vLLM API
- Tests multiple worker concurrency levels (1-20 by default)
- Performs multiple repeats for statistical validity
- Includes warmup phase for stable measurements
- Exports results to Excel with formatting

Key parameters (edit in script):
- `url`: API endpoint (default: http://localhost:8000/v1/chat/completions)
- `model`: Model name
- `max_tokens`: Max completion tokens (default: 500)
- `repeats`: Tests per worker count (default: 3)
- `warmup`: Warmup requests before measurement (default: 1)
- `worker_counts`: Concurrency levels to test

### analysis.py
Computes comprehensive metrics:
- **Basic Statistics**: Min, max, mean, std dev for throughput and latency
- **Efficiency Metrics**: Scaling efficiency, gain/loss ratios
- **Regression Analysis**: Spline fitting for trend analysis
- **Visualizations**: 6-panel dashboard of performance metrics

### patch_qwen3omni.py
Patches vLLM runtime for Qwen3-Omni compatibility:

**Fixes applied**:
1. Register `Qwen3OmniMoeForConditionalGeneration` in architecture registry
2. Inject `ProcessorMixin._get_num_multimodal_tokens` fallback
3. Register with AutoModel and patch input embeddings
4. Prepend weight mapping rules in `hf_to_vllm_mapper`
5. Tie vLLM's top-level `lm_head.weight` to model embeddings (weight tying)

All patches are:
- **Idempotent**: Safe to apply multiple times (sentinel comments prevent double-application)
- **Runtime-applied**: No source code rebuilding required
- **Non-intrusive**: Works with containerized vLLM

### test_service.sh
Integration test suite covering:
- **Health Checks**: /health and /v1/models endpoints
- **Math Reasoning**: Addition, algebra, floating-point calculations
- **Code Generation**: Python, SQL code synthesis
- **Chinese NLU**: Summarization, sentiment analysis, poetry continuation
- **Long Context**: Tests with extended conversation history
- **Streaming**: Streaming output validation
- **Audio Reasoning**: Audio file processing and analysis

Uses color-coded output (PASS/FAIL/SKIP/INFO) and detailed error reporting.

### test_multimodal.py
Comprehensive multimodal testing:
- **Images**: URL-based and base64 embedded images
- **Audio**: Synthetic and real speech samples
- **Video**: Frame-by-frame analysis
- **Mixed**: Combined image + audio + text requests
- **OCR**: Text extraction from images
- **Math**: Visual math problem solving

Generates test media locally (PNG, WAV) without external dependencies (no PIL required).

## 🌟 Key Features

### Qwen3-Omni Support
Full compatibility patches enabling:
- Multimodal inputs (text, images, audio, video)
- Automatic image token counting with smart resizing
- Audio ASR and analysis capabilities
- Mixed modality requests

### Concurrent Benchmarking
- Async request handling (asyncio + aiohttp)
- Configurable worker pools
- Per-worker throughput calculation
- First token latency measurement

### Comprehensive Metrics
- Total and per-worker throughput
- First token latency (time-to-first-token)
- Scaling efficiency analysis
- Memory utilization tracking

### Docker-based Deployment
- No host Python dependency conflicts
- Reproducible environments
- Easy multi-node scaling
- Integrated GPU access

## 🐛 Troubleshooting

### Container won't start
```bash
# Check logs
docker logs vllm-single

# Verify GPU access
docker ps --filter ancestor=nvcr.io/nvidia/vllm

# Check Docker daemon
docker info
```

### API endpoint timeout error
```bash
# Server still warming up
docker logs -f vllm-single

# Check health endpoint
curl http://localhost:8000/health

# Increase timeout in start_single.sh if needed
```

### Benchmark returns zero throughput
1. Ensure server is running: `docker ps | grep vllm`
2. Verify endpoint is accessible: `curl http://localhost:8000/v1/models`
3. Check for errors: `docker logs vllm-single | tail -50`
4. Verify model is loaded: `curl http://localhost:8000/v1/models`

### Memory issues
```bash
# Increase SHM_SIZE in config.local.env
SHM_SIZE=32g

# Or reduce GPU memory utilization
GPU_MEMORY_UTIL=0.70
```

### Multimodal tests fail
- Ensure network connectivity for CDN downloads (optional)
- Check audio HTTP server: `curl http://172.24.0.1:9999/test_audio.wav`
- Verify Qwen3-Omni patches applied: check `docker logs` for patch status

## 📈 Performance Expectations

On NVIDIA A100 single GPU:
- **Single worker**: ~50-100 tokens/s (model dependent)
- **16 workers**: ~100-200 tokens/s (varying sub-linear scaling)
- **First token latency**: 50-200ms (model and hardware dependent)

## 🔗 References

- [vLLM Documentation](https://docs.vllm.ai/)
- [Qwen3-Omni Model Card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- [NVIDIA DGX Documentation](https://docs.nvidia.com/dgx/)
- [Nsight Compute](https://developer.nvidia.com/nsight-compute)

## 📝 License

This project is provided as-is for research and evaluation purposes.

## 🤝 Contributing

Contributions welcome! Areas for enhancement:
- Multi-node deployment automation
- Additional benchmark metrics
- WebUI for performance monitoring
- Integration with vLLM metrics endpoint
- Support for additional model architectures

---

**Last Updated**: February 2025
**vLLM Version**: 0.6.0+
**GPU Target**: NVIDIA A100, H100, L40S
