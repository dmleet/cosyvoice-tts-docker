"""
CosyVoice3 TTS FastAPI Server

A FastAPI server for CosyVoice3 text-to-speech synthesis.
Supports voice cloning via prompt audio files and provides a REST API for TTS generation.
"""

# ============================================================================
# Imports
# ============================================================================

import io
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import soundfile as sf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse, StreamingResponse

# ============================================================================
# Logging Configuration
# ============================================================================

# Configure application-wide logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CosyVoice Module Setup
# ============================================================================

# Add Matcha-TTS to Python path - required for CosyVoice3 to import its dependencies
# This is a third-party submodule that CosyVoice depends on
sys.path.append("third_party/Matcha-TTS")

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

# ============================================================================
# Configuration
# ============================================================================

# Model configuration - paths and repository settings for the CosyVoice3 model
MODEL_REPO = os.getenv("MODEL_REPO", "FunAudioLLM/Fun-CosyVoice3-0.5B")
MODEL_REVISION = os.getenv("MODEL_REVISION")  # Optional: pin to specific commit hash or tag
PRETRAINED_ROOT = Path(os.getenv("PRETRAINED_ROOT", "pretrained_models"))
MODEL_NAME = os.getenv("MODEL_NAME", "Fun-CosyVoice3-0.5B")
MODEL_DIR = PRETRAINED_ROOT / MODEL_NAME

# Voice configuration - settings for voice cloning and default behavior
VOICES_DIR = Path(os.getenv("VOICES_DIR", "voices"))
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "neutral_en")
DEFAULT_INSTRUCTION = os.getenv("DEFAULT_INSTRUCTION", "Speak naturally. <|endofprompt|>")


# ============================================================================
# Data Models
# ============================================================================

@dataclass(frozen=True)
class Voice:
    """Voice metadata loaded from voice directory structure."""
    name: str  # Voice identifier (directory name)
    prompt_wav_path: str  # Path to prompt audio file (prompt.wav)
    prompt_text: str  # Text transcript of prompt audio (kept for metadata/debugging; NOT fed to model in instruct mode)


class TTSRequest(BaseModel):
    """Request model for TTS generation endpoint."""
    text: str = Field(..., min_length=1, max_length=5000, description="Text to synthesize")
    voice: Optional[str] = Field(None, description="Voice name (optional, uses default if not specified)")
    instruction: Optional[str] = Field(None, max_length=500, description="Optional per-request instruction override")


# ============================================================================
# Application State
# ============================================================================

# Initialize FastAPI application
app = FastAPI(title="CosyVoice3 TTS", version="0.3")

# Global state - initialized during startup
cosyvoice: Optional[AutoModel] = None  # CosyVoice3 model instance
voices: Dict[str, Voice] = {}  # Dictionary of available voices (name -> Voice)


# ============================================================================
# Helper Functions
# ============================================================================

def _download_model() -> None:
    """
    Download model from HuggingFace if not already present.
    
    Checks if model exists locally, and if not, downloads it from the configured
    HuggingFace repository. Creates necessary directories automatically.
    Raises RuntimeError if download fails.
    """
    if MODEL_DIR.exists():
        logger.info(f"Model already exists at {MODEL_DIR}")
        return

    try:
        from huggingface_hub import snapshot_download

        # Ensure directories exist before downloading
        PRETRAINED_ROOT.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        logger.info(f"Model missing. Downloading {MODEL_REPO} -> {MODEL_DIR} ...")
        snapshot_download(
            repo_id=MODEL_REPO,
            revision=MODEL_REVISION,  # None if not specified
            local_dir=str(MODEL_DIR),
        )
        logger.info("Model download complete.")
    except Exception as e:
        error_msg = f"Failed to download model {MODEL_REPO}: {e}"
        logger.error(error_msg, exc_info=True)
        raise RuntimeError(error_msg) from e


def _read_text_file(p: Path) -> str:
    """Read and strip whitespace from a text file."""
    return p.read_text(encoding="utf-8").strip()


def _load_voices(voices_dir: Path) -> Dict[str, Voice]:
    """
    Load and preprocess voice prompts from directory structure.
    
    Scans the voices directory for subdirectories containing prompt.wav and prompt.txt files.
    Each valid voice directory becomes a Voice entry in the returned dictionary.
    
    Expected structure:
        voices/
            voice_name/
                prompt.wav  (audio sample)
                prompt.txt  (text transcript)
    
    Args:
        voices_dir: Path to the voices directory
        
    Returns:
        Dictionary mapping voice names to Voice objects
        
    Raises:
        RuntimeError: If voices directory doesn't exist or no valid voices found
    """
    if not voices_dir.exists():
        raise RuntimeError(f"VOICES_DIR does not exist: {voices_dir.resolve()}")

    out: Dict[str, Voice] = {}
    # Iterate through subdirectories (each represents a voice)
    for d in sorted(p for p in voices_dir.iterdir() if p.is_dir()):
        wav = d / "prompt.wav"
        txt = d / "prompt.txt"
        # Skip directories missing required files
        if not wav.exists() or not txt.exists():
            continue

        prompt_text = _read_text_file(txt)
        # Skip voices with empty prompt text
        if not prompt_text:
            continue

        out[d.name] = Voice(
            name=d.name,
            prompt_wav_path=str(wav),
            prompt_text=prompt_text,
        )

    if not out:
        raise RuntimeError(
            f"No valid voices found under {voices_dir.resolve()} "
            f"(expected voices/<name>/prompt.wav and prompt.txt)."
        )

    return out


def _pick_voice(name: Optional[str]) -> Voice:
    """
    Select a voice by name, falling back to default if not specified.
    
    Args:
        name: Optional voice name (uses DEFAULT_VOICE if None)
        
    Returns:
        Voice object for the selected voice
        
    Raises:
        HTTPException: If voices aren't loaded or voice name is invalid
    """
    if not voices:
        raise HTTPException(status_code=503, detail="Voices not loaded")

    vname = (name or DEFAULT_VOICE).strip()
    if vname in voices:
        return voices[vname]

    raise HTTPException(
        status_code=400,
        detail=f"Unknown voice '{vname}'. Available: {sorted(voices.keys())}",
    )


def _normalize_instruction(instr: Optional[str]) -> str:
    """
    Normalize instruction text to ensure proper CosyVoice format.
    
    CosyVoice's instruct mode requires the "<|endofprompt|>" delimiter at the end.
    This function ensures it's present exactly once at the end of the instruction.
    
    Args:
        instr: Optional instruction text (uses DEFAULT_INSTRUCTION if None)
        
    Returns:
        Normalized instruction string with delimiter at the end
    """
    s = (instr or DEFAULT_INSTRUCTION).strip()
    # CosyVoice instruct expects the delimiter; ensure it's present exactly once at end.
    if "<|endofprompt|>" not in s:
        s = s + "<|endofprompt|>"
    elif not s.endswith("<|endofprompt|>"):
        # If user inserted delimiter mid-string, leave it, but also ensure it ends with one.
        s = s + "<|endofprompt|>"
    return s


# ============================================================================
# Application Lifecycle Events
# ============================================================================

@app.on_event("startup")
def _startup() -> None:
    """
    Initialize model and load voices on application startup.
    
    This function runs once when the FastAPI application starts:
    1. Downloads model if not present
    2. Loads the CosyVoice3 model into memory
    3. Scans and loads all available voices
    4. Logs GPU/CUDA availability
    5. Performs a warm-up inference to reduce first-request latency
    
    Raises:
        RuntimeError: If model download, loading, or voice loading fails
    """
    global cosyvoice, voices

    # Step 1: Ensure model is downloaded
    try:
        _download_model()
    except RuntimeError as e:
        logger.critical(f"Startup failed: {e}")
        raise

    # Step 2: Load the CosyVoice3 model
    try:
        logger.info(f"Loading model from {MODEL_DIR}...")
        cosyvoice = AutoModel(model_dir=MODEL_DIR)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.critical(f"Failed to load model: {e}", exc_info=True)
        raise RuntimeError(f"Model loading failed: {e}") from e

    # Step 3: Load all available voices
    try:
        voices = _load_voices(VOICES_DIR)
        logger.info(f"Loaded voices: {', '.join(sorted(voices.keys()))}")
    except RuntimeError as e:
        logger.critical(f"Failed to load voices: {e}")
        raise

    # Warn if default voice is not available
    if DEFAULT_VOICE not in voices:
        logger.warning(
            f"DEFAULT_VOICE '{DEFAULT_VOICE}' not found; using '{next(iter(voices))}'"
        )

    # Step 4: Log GPU/CUDA status
    if torch.cuda.is_available():
        logger.info("CUDA: True")
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"ARCH: {torch.cuda.get_arch_list()}")
    else:
        logger.warning("CUDA: False (this will be slow)")

    # Step 5: Warm-up inference to reduce first-request latency
    # This initializes CUDA kernels and model weights in GPU memory
    try:
        v = _pick_voice(DEFAULT_VOICE if DEFAULT_VOICE in voices else next(iter(voices)))
        _ = list(
            cosyvoice.inference_instruct2(
                "Warmup.",
                _normalize_instruction(DEFAULT_INSTRUCTION),
                v.prompt_wav_path,
                stream=False,
            )
        )
        logger.info("Warmup: OK")
    except Exception as e:
        # Warm-up failure is non-critical - log warning but continue
        logger.warning(f"Warmup: skipped/failed ({e})")


@app.on_event("shutdown")
def shutdown_event():
    """
    Called when the FastAPI application is shutting down.
    """
    logger.info("Shutting down CosyVoice TTS server")


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/health")
def health():
    """
    Health check endpoint for monitoring and container health checks.
    
    Returns system status including CUDA availability, PyTorch version,
    model directory, available voices, and default voice configuration.
    
    Returns:
        JSON response with health status information
    """
    return JSONResponse(
        {
            "ok": True,
            "cuda": torch.cuda.is_available(),
            "torch": torch.__version__,
            "model_dir": str(MODEL_DIR),
            "voices": sorted(list(voices.keys())),
            "default_voice": DEFAULT_VOICE if DEFAULT_VOICE in voices else next(iter(voices.keys()), None),
            "mode": "instruct2",
        }
    )


@app.get("/voices")
def list_voices():
    """
    List all available voices with metadata.
    
    Returns a list of all loaded voices with their names, prompt file paths,
    and a preview of the prompt text (truncated to 80 characters for readability).
    
    Returns:
        JSON response with list of voice metadata
    """
    return JSONResponse(
        {
            "voices": [
                {
                    "name": v.name,
                    "prompt_wav": v.prompt_wav_path,
                    # Expose only a short preview of prompt_text (debug friendly)
                    "prompt_text_preview": (v.prompt_text[:80] + ("…" if len(v.prompt_text) > 80 else "")),
                }
                for v in (voices[k] for k in sorted(voices.keys()))
            ]
        }
    )


@app.post("/tts")
def tts(req: TTSRequest):
    """
    Generate speech from text using the specified voice.
    
    Main TTS endpoint that performs text-to-speech synthesis:
    1. Validates and selects the voice
    2. Normalizes the instruction text
    3. Runs CosyVoice3 inference
    4. Converts output to WAV format
    5. Returns audio stream with appropriate headers
    
    Args:
        req: TTSRequest containing text, optional voice name, and optional instruction
        
    Returns:
        StreamingResponse with WAV audio data
        
    Raises:
        HTTPException: If model not loaded, voice invalid, or inference fails
    """
    if cosyvoice is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Step 1: Select voice (uses default if not specified)
        v = _pick_voice(req.voice)
        # Step 2: Normalize instruction to ensure proper format
        instruction = _normalize_instruction(req.instruction)

        logger.info(f"TTS request: voice={v.name}, text_length={len(req.text)}")

        # Step 3: Run CosyVoice3 inference
        # inference_instruct2 returns a generator, so we convert to list
        outs = list(
            cosyvoice.inference_instruct2(
                req.text,
                instruction,
                v.prompt_wav_path,
                stream=False,
            )
        )

        # Step 4: Extract audio tensor and sample rate
        wav = outs[0]["tts_speech"].detach().cpu()  # Move to CPU for audio encoding
        sr = cosyvoice.sample_rate

        # Step 5: Clear GPU cache to free memory for next request
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step 6: Encode audio to WAV format in memory
        buf = io.BytesIO()
        sf.write(buf, wav.squeeze().numpy(), sr, format="WAV", subtype="PCM_16")
        buf.seek(0)

        # Step 7: Generate filename for Content-Disposition header
        voice_name = req.voice or DEFAULT_VOICE
        filename = f"tts_{voice_name}.wav"

        # Step 8: Return streaming response with caching headers
        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={
                "Cache-Control": "public, max-age=3600",  # Cache for 1 hour
                "Content-Disposition": f'attachment; filename="{filename}"'
            }
        )
    except HTTPException:
        # Re-raise HTTP exceptions (e.g., from _pick_voice) without modification
        raise
    except Exception as e:
        # Log full exception details and return user-friendly error
        logger.error(f"TTS error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")
