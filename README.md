# CosyVoice3 TTS Docker

A Docker container for CosyVoice3 Text-to-Speech (TTS) using FastAPI.

## Features

- FastAPI-based REST API
- CosyVoice3 TTS model support
- GPU acceleration support (CUDA)
- Supports Nvidia Blackwell architecture

## Prerequisites

- Docker with GPU support (NVIDIA Docker runtime)
- NVIDIA GPU with CUDA support (recommended)

## Quick Start

### Build the Image

```bash
docker build -t cosyvoice3-tts .
```

### Run the Container

```bash
docker run -d \
  --name cosyvoice3 \
  --gpus all \
  -p 8000:8000 \
  -v /path/to/models:/workspace/CosyVoice/pretrained_models \
  -v /path/to/voices:/workspace/CosyVoice/voices \
  cosyvoice3-tts
```

### Test the API

```bash
# Health check
curl http://localhost:8000/health

# List available voices
curl http://localhost:8000/voices

# Generate speech
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, this is a test.", "voice": "neutral_en"}' \
  --output output.wav
```

## Volume Mounts

The container expects two volumes to be mounted:

1. **Models Volume**: `/workspace/CosyVoice/pretrained_models`
   - Contains the CosyVoice3 model files
   - If the model is not present, it will be automatically downloaded from HuggingFace on first startup
   - Model structure: `pretrained_models/Fun-CosyVoice3-0.5B/`

2. **Voices Volume**: `/workspace/CosyVoice/voices`
   - Contains voice prompt files for voice cloning
   - Each voice should be in its own directory with:
     - `prompt.wav`: Audio sample of the voice
     - `prompt.txt`: Text transcript of the prompt audio
   - Example structure:
     ```
     voices/
       neutral_en/
         prompt.wav
         prompt.txt
       custom_voice/
         prompt.wav
         prompt.txt
     ```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_REPO` | `FunAudioLLM/Fun-CosyVoice3-0.5B` | HuggingFace model repository |
| `MODEL_REVISION` | `None` | Optional model revision/tag/commit hash |
| `PRETRAINED_ROOT` | `pretrained_models` | Base directory for models |
| `MODEL_NAME` | `Fun-CosyVoice3-0.5B` | Model directory name |
| `VOICES_DIR` | `voices` | Path to voices directory |
| `DEFAULT_VOICE` | `neutral_en` | Default voice name |
| `DEFAULT_INSTRUCTION` | `Speak naturally. <\|endofprompt\|>` | Default instruction text |

### Example with Custom Environment Variables

```bash
docker run -d \
  --name cosyvoice3 \
  --gpus all \
  -p 8000:8000 \
  -e MODEL_REPO="FunAudioLLM/Fun-CosyVoice3-0.5B" \
  -e DEFAULT_VOICE="custom_voice" \
  -v /path/to/models:/workspace/CosyVoice/pretrained_models \
  -v /path/to/voices:/workspace/CosyVoice/voices \
  cosyvoice3-tts
```

## API Endpoints

### GET /health

Health check endpoint. Returns system status and configuration.

**Response:**
```json
{
  "ok": true,
  "cuda": true,
  "torch": "2.9.1",
  "model_dir": "pretrained_models/Fun-CosyVoice3-0.5B",
  "voices": ["neutral_en", "custom_voice"],
  "default_voice": "neutral_en",
  "mode": "instruct2"
}
```

### GET /voices

List all available voices with metadata.

**Response:**
```json
{
  "voices": [
    {
      "name": "neutral_en",
      "prompt_wav": "voices/neutral_en/prompt.wav",
      "prompt_text_preview": "This is a sample of the voice..."
    }
  ]
}
```

### POST /tts

Generate speech from text.

**Request Body:**
```json
{
  "text": "Hello, this is a test message.",
  "voice": "neutral_en",
  "instruction": "Speak naturally. <|endofprompt|>"
}
```

**Parameters:**
- `text` (required): Text to synthesize (1-5000 characters)
- `voice` (optional): Voice name (uses default if not specified)
- `instruction` (optional): Custom instruction text (max 500 characters)

**Response:**
- Content-Type: `audio/wav`
- Returns WAV audio file (16-bit PCM)

**Example:**
```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello, world!",
    "voice": "neutral_en",
    "instruction": "Speak with enthusiasm. <|endofprompt|>"
  }' \
  --output output.wav
```

## Voice Setup

To add a new voice:

1. Create a directory under your voices volume: `voices/your_voice_name/`
2. Add `prompt.wav` - a short audio sample (recommended: 5-10 seconds)
3. Add `prompt.txt` - the exact text transcript of the audio
4. Restart the container

**Best Practices:**
- Use clear, high-quality audio recordings
- Keep prompt audio between 5-10 seconds
- Ensure prompt.txt exactly matches what is spoken in prompt.wav
- Use clear speech without background noise

## Troubleshooting

### Model Download Issues

If the model fails to download:
- Check internet connectivity
- Verify HuggingFace access (may require authentication token)
- Check disk space availability
- Review container logs: `docker logs cosyvoice3`

### GPU Not Detected

If CUDA is not available:
- Ensure NVIDIA Docker runtime is installed
- Verify GPU is accessible: `nvidia-smi`
- Check Docker GPU access: `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi`
- Container will fall back to CPU (much slower)

### Voice Not Found

If you get "Unknown voice" errors:
- Verify voice directory structure (must have `prompt.wav` and `prompt.txt`)
- Check volume mount is correct
- Review container logs for voice loading errors
- Use `/voices` endpoint to list available voices

### Out of Memory

If you encounter GPU memory errors:
- Reduce batch size (if applicable)
- Use smaller model variant
- Ensure no other processes are using GPU
- Check available GPU memory: `nvidia-smi`

### Container Won't Start

Common issues:
- Check volume mounts exist and are accessible
- Verify Docker has GPU access
- Review logs: `docker logs cosyvoice3`
- Ensure ports are not already in use

## Development

### Building from Source

```bash
# Clone repository
git clone <repository-url>
cd cv-docker

# Build image
docker build -t cosyvoice3-tts .
```

## Architecture

The application uses a multi-stage Docker build:

1. **Builder stage**: Compiles Python wheels and clones CosyVoice repository
2. **Runtime stage**: Minimal runtime with pre-built wheels, no build tools

Key components:
- FastAPI for REST API
- CosyVoice3 for TTS inference
- PyTorch for model execution
- SoundFile for audio I/O

## Security

- Container runs as non-root user (`appuser`)
- Input validation on all API endpoints
- Proper error handling to prevent information leakage
- Health checks for monitoring

## Performance

- GPU acceleration for faster inference
- Model warm-up on startup to reduce first-request latency
- GPU memory cleanup after each inference
- Response caching headers for client-side caching

## License

This project is licensed under the Apache License 2.0.

This repository contains infrastructure and server code only.
Pretrained model weights are not distributed and may be subject
to additional license terms.

## Acknowledgments

- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) - The underlying TTS model
- [FunAudioLLM](https://github.com/FunAudioLLM) - Model developers

