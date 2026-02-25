#!/usr/bin/env bash
set -euo pipefail

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# vLLM DGX Spark - Single Node Start Script
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Simplified script for single-node deployment (1 GPU, no Ray cluster)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load configuration
if [ -f "${SCRIPT_DIR}/config.local.env" ]; then
  source "${SCRIPT_DIR}/config.local.env"
elif [ -f "${SCRIPT_DIR}/config.env" ]; then
  source "${SCRIPT_DIR}/config.env"
fi

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Configuration with defaults (Single Node)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Docker
VLLM_IMAGE="${VLLM_IMAGE:-nvcr.io/nvidia/vllm:25.11-py3}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-single}"
SHM_SIZE="${SHM_SIZE:-16g}"

# Model
MODEL="${MODEL:-openai/gpt-oss-20b}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTIL="${GPU_MEMORY_UTIL:-0.85}"
SWAP_SPACE="${SWAP_SPACE:-16}"
DTYPE="${DTYPE:-auto}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-all}"

# Ports
VLLM_PORT="${VLLM_PORT:-8000}"

# NCU profiling (optional)
ENABLE_NCU="${ENABLE_NCU:-false}"                     # Set to true to enable NCU profiling
NCU_HOST_OUT_DIR="${NCU_HOST_OUT_DIR:-/tmp/ncu_vllm_reports}"  # Host directory
NCU_CONT_OUT_DIR="${NCU_CONT_OUT_DIR:-/mnt/ncu}"      # Container mount point
NCU_METRICS="${NCU_METRICS:-dram__bytes_read.sum,dram__bytes_write.sum}"


# Storage
HF_CACHE="${HF_CACHE:-/raid/hf-cache}"
HF_TOKEN="${HF_TOKEN:-}"

# vLLM options
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-false}"
LOAD_FORMAT="${LOAD_FORMAT:-safetensors}"

# Auto-detect MoE models for expert parallelism
if [ -z "${ENABLE_EXPERT_PARALLEL:-}" ]; then
  if echo "${MODEL}" | grep -qiE "(gpt-oss|mixtral|deepseek.*moe|qwen.*moe)"; then
    ENABLE_EXPERT_PARALLEL="true"
  else
    ENABLE_EXPERT_PARALLEL="false"
  fi
fi

EXTRA_ARGS="${EXTRA_ARGS:-}"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helper Functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

log() {
  echo "[$(date +'%Y-%m-%d %H:%M:%S')] $*"
}

error() {
  echo "[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $*" >&2
  exit 1
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Parse Arguments
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SKIP_PULL=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-pull)
      SKIP_PULL=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [OPTIONS]"
      echo ""
      echo "Options:"
      echo "  --skip-pull          Skip Docker image pull (faster restart)"
      echo "  -h, --help           Show this help"
      echo ""
      echo "Configuration is read from config.env or config.local.env"
      echo ""
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Configuration Summary
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log "vLLM Single Node Deployment"
log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log "Model:           ${MODEL}"
log "Tensor Parallel: ${TENSOR_PARALLEL} (single GPU)"
log "Container:       ${CONTAINER_NAME}"
log "Port:            ${VLLM_PORT}"
log "HF Cache:        ${HF_CACHE}"
log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Stop Existing Container
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

log "Stopping any existing container..."
docker compose -f "${SCRIPT_DIR}/docker-compose.yml" down 2>/dev/null || true

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pull Docker Image
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if [ "${SKIP_PULL}" != "true" ]; then
  log "Pulling Docker image: ${VLLM_IMAGE}"
  if ! docker compose -f "${SCRIPT_DIR}/docker-compose.yml" pull; then
    error "Failed to pull Docker image: ${VLLM_IMAGE}"
  fi
else
  log "Skipping Docker image pull (--skip-pull)"
fi

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Start Container
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

log "Starting vLLM container via Docker Compose..."
docker compose -f "${SCRIPT_DIR}/docker-compose.yml" up -d

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Wait for Server
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

log "Waiting for vLLM server to be ready..."
log "Follow logs with: docker logs -f ${CONTAINER_NAME}"

TIMEOUT=600
START_TIME=$(date +%s)

while true; do
  # Check /health or /v1/models endpoint
  if curl -s "http://localhost:${VLLM_PORT}/health" >/dev/null 2>&1 || \
     curl -s "http://localhost:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    log "✅ vLLM server is ready!"
    log "API endpoint: http://localhost:${VLLM_PORT}/v1/chat/completions"
    break
  fi
  
  CURRENT_TIME=$(date +%s)
  ELAPSED=$((CURRENT_TIME - START_TIME))
  
  if [ ${ELAPSED} -gt ${TIMEOUT} ]; then
    error "Timeout waiting for vLLM server (${TIMEOUT}s)"
  fi
  
  if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    error "Container ${CONTAINER_NAME} stopped unexpectedly. Check logs: docker logs ${CONTAINER_NAME}"
  fi
  
  sleep 5
done

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Success
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log "✅ vLLM Single Node Deployment Complete"
log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log ""
log "📋 Next steps:"
log "  1. Test the API:"
log "     curl http://localhost:${VLLM_PORT}/v1/models"
log ""
log "  2. Send a chat request:"
log "     curl http://localhost:${VLLM_PORT}/v1/chat/completions \\"
log "       -H 'Content-Type: application/json' \\"
log "       -d '{\"model\": \"${MODEL}\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello!\"}]}'"
log ""
log "  3. View logs:"
log "     docker logs -f ${CONTAINER_NAME}"
log ""
log "  4. Stop the server:"
log "     bash stop_single_node.sh"
log ""
log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
