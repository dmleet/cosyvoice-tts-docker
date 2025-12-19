# ============================================================================
# Multi-Stage Docker Build for CosyVoice3 TTS
#
# This Dockerfile uses a multi-stage build to optimize image size:
# 1. Builder stage: Compiles Python wheels and clones CosyVoice repository
# 2. Runtime stage: Minimal runtime image with pre-built wheels (no build tools)
# ============================================================================

# ---------- Builder Stage ----------
# This stage contains build tools and compiles all Python packages into wheels.
# The wheels are then used in the runtime stage, avoiding the need for build tools there.

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime AS builder

# Environment variables for build optimization
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install build dependencies
# - git: For cloning CosyVoice repository
# - ffmpeg, libsndfile1: Audio processing libraries
# - build-essential, g++, python3-dev: Required for compiling Python packages (e.g., pyworld)
RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      ffmpeg \
      libsndfile1 \
      build-essential \
      g++ \
      python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/CosyVoice

# Clone CosyVoice repository with submodules
# Using shallow clone (--depth 1) to reduce repository size
RUN git clone --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/FunAudioLLM/CosyVoice.git ./

# Upgrade pip and install build tools
RUN python -m pip install -U pip setuptools wheel

# Copy requirements file first (changes less frequently, improves Docker layer caching)
# This allows Docker to cache the wheel-building step if requirements don't change
COPY reqs.docker.txt /workspace/CosyVoice/reqs.docker.txt

# Build all Python packages into wheels
# This pre-compiles all dependencies (including C extensions like pyworld) so they
# don't need to be compiled in the runtime stage, which won't have build tools.
RUN mkdir -p /wheels && \
    pip wheel --wheel-dir /wheels -r reqs.docker.txt

# Copy server code last (changes most frequently)
# Placing this after wheel building maximizes cache hits for the expensive wheel step
COPY server.py /workspace/CosyVoice/server.py


# ---------- Runtime Stage ----------
# This stage contains only runtime dependencies and pre-built wheels.
# No build tools are included, reducing image size and attack surface.

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime AS runtime

# Environment variables for runtime optimization
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install only runtime OS dependencies (NO compiler/build tools)
# - ffmpeg: Audio processing
# - libsndfile1: Audio file I/O library
# - curl: For health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 \
      curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/CosyVoice

# Copy CosyVoice repository and server code from builder stage
COPY --from=builder /workspace/CosyVoice /workspace/CosyVoice

# Install Python packages from wheels using BuildKit bind mount
# This optimization prevents wheels from being copied into the final image:
# - --mount=type=bind: Mounts wheels directory from builder stage temporarily
# - Wheels are accessed during pip install but never become part of final image layers
# - This saves ~4.3GB compared to copying wheels then deleting them
#
# After installation, perform aggressive cleanup to reduce image size:
# - Remove pip cache and conda package cache
# - Run conda clean to remove all cached packages
# - Delete Python bytecode files (*.pyc) and __pycache__ directories
# - Delete static library files (*.a) - not needed at runtime
# - Delete header files (/opt/conda/include) - not needed at runtime
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-index --find-links=/wheels -r reqs.docker.txt && \
    rm -rf /root/.cache /opt/conda/pkgs && \
    conda clean -afy && \
    find /opt/conda -name "*.pyc" -delete && \
    find /opt/conda -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true && \
    find /opt/conda -name "*.a" -delete && \
    rm -rf /opt/conda/include

# ============================================================================
# Security Configuration
# ============================================================================

# Create non-root user for running the application
# Running as non-root reduces security risk if container is compromised
RUN groupadd -r appuser && useradd -r -g appuser appuser && \
    chown -R appuser:appuser /workspace/CosyVoice

# Create cache directories for non-root user with proper permissions
# These directories are needed for:
# - HuggingFace model cache
# - Matplotlib configuration
# - Numba cache (disabled but directory still needed)
RUN mkdir -p /home/appuser/.cache/huggingface /home/appuser/.config/matplotlib /tmp/numba_cache && \
    chown -R appuser:appuser /home/appuser /tmp/numba_cache

# Set environment variables for cache directories (must be set before USER switch)
# These ensure libraries write to writable directories instead of system locations
ENV HF_HOME=/home/appuser/.cache/huggingface \
    TRANSFORMERS_CACHE=/home/appuser/.cache/huggingface \
    MPLCONFIGDIR=/home/appuser/.config/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    NUMBA_DISABLE_CACHING=1

# ============================================================================
# Volume Configuration
# ============================================================================

# Declare volumes for models and voices (must be mounted at runtime)
# - voices: Contains voice prompt files (prompt.wav and prompt.txt per voice)
# - pretrained_models: Contains the CosyVoice3 model files
# These are declared as volumes so they can be mounted from host or other containers
VOLUME ["/workspace/CosyVoice/voices", "/workspace/CosyVoice/pretrained_models"]

# Switch to non-root user (must be done after all root operations)
USER appuser

# ============================================================================
# Network Configuration
# ============================================================================

# Expose the FastAPI server port
EXPOSE 8000

# ============================================================================
# Health Check Configuration
# ============================================================================

# Docker health check for container orchestration
# - interval=30s: Check every 30 seconds
# - timeout=10s: Each check must complete within 10 seconds
# - start-period=60s: Allow 60 seconds for startup before marking unhealthy
# - retries=3: Mark unhealthy after 3 consecutive failures
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ============================================================================
# Application Startup
# ============================================================================

# Production uvicorn settings
# - workers=1: Single worker (required for GPU workloads to avoid conflicts)
# - timeout-keep-alive=30: Keep connections alive for 30 seconds
# - log-level=info: Production logging level
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--timeout-keep-alive", "30", "--log-level", "info"]
