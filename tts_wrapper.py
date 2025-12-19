# src/tts_wrapper.py
import asyncio
import base64
import io
import tempfile
from pathlib import Path

import httpx
import numpy as np
from indextts.infer_v2 import IndexTTS2
from scipy.io.wavfile import write as write_wav


class TTSManager:
    def __init__(self):
        self.model: IndexTTS2 | None = None

    def load_model(self, model_dir: str, cfg_path: str):
        """Loads the IndexTTS2 model from a directory."""
        if not Path(model_dir).exists():
            raise FileNotFoundError(f"Model directory not found at {model_dir}")
        if not Path(cfg_path).exists():
            raise FileNotFoundError(f"Config file not found at {cfg_path}")
        
        # Instantiate the model. Assuming default hardware settings for the server.
        # You can expose more options (fp16, device, etc.) here if needed.
        self.model = IndexTTS2(cfg_path=cfg_path, model_dir=model_dir)
        print(">> IndexTTS2 model loaded successfully for the API server.")

tts_manager = TTSManager()
HTTP_CLIENT = httpx.AsyncClient(timeout=30.0)
MODEL_INFO_URL = "https://huggingface.co/spaces/kadir-bel/index-tts-models/raw/main/model_info.json"


import logging
import os
from .log_config import LOG_FILE

log = logging.getLogger(__name__)

# --- Paths ---
# Get the project root directory by going up two levels from the current file's directory
# (src/tts_wrapper.py -> src -> project_root)
PROJECT_ROOT = Path(__file__).parent.parent
# Define paths relative to the project root
VOICE_PROMPTS_DIR = PROJECT_ROOT / "examples"

def _to_base64_wav(audio_data: np.ndarray, sample_rate: int) -> str:
    """Converts a numpy audio array to a base64 encoded WAV string."""
    with io.BytesIO() as buffer:
        write_wav(buffer, sample_rate, audio_data)
        buffer.seek(0)
        audio_bytes = buffer.read()
        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
    return audio_b64


async def text_to_speech_impl(
    text: str,
    reference_voice_filename: str,
    emo_text: str | None = None,
    emo_audio_b64: str | None = None,
    emo_vector: list[float] | None = None,
) -> str:
    """Implementation for the text_to_speech tool using a preset reference audio."""
    log.info("Executing 'text_to_speech_impl' with emotion control...")
    log.debug(f"Text: '{text[:80]}...', Reference file: '{reference_voice_filename}', Emo Text: {emo_text}, Emo Audio: {emo_audio_b64 is not None}, Emo Vector: {emo_vector}")

    if not tts_manager.model:
        log.error("TTS model is not loaded.")
        raise RuntimeError("TTS model is not loaded.")

    loop = asyncio.get_running_loop()
    
    reference_audio_path = VOICE_PROMPTS_DIR / reference_voice_filename
    if not reference_audio_path.is_file():
        log.error(f"Reference voice file not found at path: {reference_audio_path}")
        raise ValueError(f"Reference voice '{reference_voice_filename}' not found.")

    # --- Emotion Handling ---
    emo_audio_path = None
    temp_files_to_clean = []

    if emo_audio_b64:
        try:
            emo_audio_bytes = base64.b64decode(emo_audio_b64)
            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            temp_files_to_clean.append(tmp_path)
            with os.fdopen(fd, 'wb') as tmp_file:
                tmp_file.write(emo_audio_bytes)
            emo_audio_path = tmp_path
            log.info(f"Created temporary emotion reference audio at: {emo_audio_path}")
        except Exception as e:
            log.error(f"Failed to process emo_audio_b64: {e}", exc_info=True)
            # Clean up any created temp files
            for f in temp_files_to_clean: os.remove(f)
            raise ValueError("Invalid emo_audio_b64 data.")

    try:
        def run_inference():
            log.info("Starting TTS inference in executor...")
            result_tuple = tts_manager.model.infer(
                spk_audio_prompt=str(reference_audio_path),
                text=text,
                output_path=None,
                emo_audio_prompt=emo_audio_path,
                emo_vector=emo_vector,
                use_emo_text=bool(emo_text),
                emo_text=emo_text,
            )
            log.info("Finished TTS inference in executor.")
            return result_tuple

        sample_rate, audio_data = await loop.run_in_executor(None, run_inference)
    finally:
        # Ensure all temporary emotion files are deleted
        for f in temp_files_to_clean:
            os.remove(f)
            log.debug(f"Cleaned up temporary emotion file: {f}")

    if audio_data is None:
        raise RuntimeError("TTS inference failed and returned no audio data.")
        
    log.info("Successfully completed 'text_to_speech_impl'.")
    return _to_base64_wav(audio_data, sample_rate)


async def voice_conversion_impl(
    text: str,
    reference_audio_b64: str,
    emo_text: str | None = None,
    emo_audio_b64: str | None = None,
    emo_vector: list[float] | None = None,
) -> str:
    """Implementation for the voice_conversion tool with Base64 audio."""
    log.info("Executing 'voice_conversion_impl' with emotion control...")
    log.debug(f"Text: '{text[:80]}...', Emo Text: {emo_text}, Emo Audio: {emo_audio_b64 is not None}, Emo Vector: {emo_vector}")

    if not tts_manager.model:
        log.error("TTS model is not loaded.")
        raise RuntimeError("TTS model is not loaded.")

    temp_files_to_clean = []
    try:
        # --- Speaker Reference Handling ---
        try:
            spk_ref_bytes = base64.b64decode(reference_audio_b64)
        except (base64.binascii.Error, TypeError) as e:
            raise ValueError(f"Invalid Base64 for speaker reference audio: {e}")

        fd, spk_tmp_path = tempfile.mkstemp(suffix=".wav")
        temp_files_to_clean.append(spk_tmp_path)
        with os.fdopen(fd, 'wb') as tmp_file:
            tmp_file.write(spk_ref_bytes)

        # --- Emotion Reference Handling ---
        emo_audio_path = None
        if emo_audio_b64:
            try:
                emo_audio_bytes = base64.b64decode(emo_audio_b64)
                fd_emo, emo_tmp_path = tempfile.mkstemp(suffix=".wav")
                temp_files_to_clean.append(emo_tmp_path)
                with os.fdopen(fd_emo, 'wb') as tmp_file_emo:
                    tmp_file_emo.write(emo_audio_bytes)
                emo_audio_path = emo_tmp_path
                log.info(f"Created temporary emotion reference audio at: {emo_audio_path}")
            except Exception as e:
                raise ValueError(f"Invalid emo_audio_b64 data: {e}")

        loop = asyncio.get_running_loop()
        def run_inference():
            log.info(f"Starting VC inference in executor with temp file: {spk_tmp_path}")
            result_tuple = tts_manager.model.infer(
                spk_audio_prompt=spk_tmp_path,
                text=text,
                output_path=None,
                emo_audio_prompt=emo_audio_path,
                emo_vector=emo_vector,
                use_emo_text=bool(emo_text),
                emo_text=emo_text,
            )
            log.info("Finished VC inference in executor.")
            return result_tuple

        sample_rate, audio_data = await loop.run_in_executor(None, run_inference)

    finally:
        # Ensure all temporary files are always deleted
        for f in temp_files_to_clean:
            os.remove(f)
            log.debug(f"Cleaned up temporary file: {f}")

    if audio_data is None:
        raise RuntimeError("Voice Conversion inference failed and returned no audio data.")

    log.info("Successfully completed 'voice_conversion_impl'.")
    return _to_base64_wav(audio_data, sample_rate)


async def list_available_voices_impl() -> list[str]:
    """Implementation for the list_available_voices tool."""
    log.info("Executing 'list_available_voices_impl'...")
    log.debug(f"Checking for voice files in: {VOICE_PROMPTS_DIR.resolve()}")
    if not VOICE_PROMPTS_DIR.is_dir():
        log.warning(f"Voice prompts directory not found: {VOICE_PROMPTS_DIR.resolve()}")
        return []
    
    wav_files = [f for f in os.listdir(VOICE_PROMPTS_DIR) if f.lower().endswith('.wav')]
    log.info(f"Found {len(wav_files)} available voices.")
    log.debug(f"Voice files found: {wav_files}")
    return wav_files


async def get_server_logs_impl(lines: int = 100) -> str:
    """
    Implementation for the get_server_logs tool.
    Reads the last N lines of the log file.
    """
    log.info("Executing 'get_server_logs_impl'...")
    log.debug(f"Requesting last {lines} lines from log file: {LOG_FILE.resolve()}")
    loop = asyncio.get_running_loop()

    def read_log_tail():
        if not LOG_FILE.is_file():
            log.warning(f"Log file not found at {LOG_FILE.resolve()}")
            return "Log file does not exist yet."
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                log_lines = f.readlines()
                result = "".join(log_lines[-lines:])
                log.info(f"Returning last {lines} lines of log file ({len(result)} characters).")
                return result
        except Exception as e:
            log.error(f"Error reading log file: {e}", exc_info=True)
            return f"Error reading log file: {e}"

    return await loop.run_in_executor(None, read_log_tail)


async def list_pretrained_models_impl() -> list[dict]:
    """Implementation for the list_pretrained_models tool."""
    log.info("Executing 'list_pretrained_models_impl'...")
    try:
        async with HTTP_CLIENT as client:
            response = await client.get(MODEL_INFO_URL)
            response.raise_for_status()
            models = response.json()
        
        formatted_models = []
        for lang, lang_models in models.items():
            for model_key, model_value in lang_models.items():
                formatted_models.append({
                    "name": f"{lang}/{model_key}",
                    "description": model_value.get("description", "No description"),
                    "language": lang
                })
        log.info(f"Successfully parsed {len(formatted_models)} pretrained models.")
        return formatted_models
    except httpx.RequestError as e:
        log.error(f"Failed to fetch model list from Hugging Face: {e}", exc_info=True)
        raise RuntimeError(f"Failed to fetch model list from Hugging Face: {e}")
    except Exception as e:
        log.error(f"Failed to parse model list: {e}", exc_info=True)
        raise RuntimeError(f"Failed to parse model list: {e}")

async def upload_voice_sample_impl(filename: str, audio_b64: str) -> dict:
    """
    Implementation for the upload_voice_sample tool.
    Decodes a base64 string and saves it as a .wav file in the examples directory.
    """
    log.info("Executing 'upload_voice_sample_impl'...")
    
    # --- Security Sanity Check ---
    # Sanitize the filename to prevent path traversal attacks (e.g., "../../../etc/passwd")
    # os.path.basename will extract the filename part from any path.
    safe_filename = os.path.basename(filename)
    if not safe_filename.lower().endswith(".wav"):
        log.error(f"Upload failed: Filename '{safe_filename}' does not end with .wav")
        raise ValueError("Filename must have a .wav extension.")
    
    if safe_filename != filename:
        log.warning(f"Original filename '{filename}' was sanitized to '{safe_filename}'.")

    save_path = VOICE_PROMPTS_DIR / safe_filename
    log.debug(f"Attempting to save uploaded voice to: {save_path.resolve()}")

    try:
        audio_bytes = base64.b64decode(audio_b64)
    except (base64.binascii.Error, TypeError) as e:
        log.error(f"Upload failed: Invalid Base64 data received. Error: {e}", exc_info=True)
        raise ValueError(f"Invalid Base64 data provided: {e}")

    loop = asyncio.get_running_loop()

    def write_file():
        try:
            with open(save_path, "wb") as f:
                f.write(audio_bytes)
            log.info(f"Successfully saved uploaded file to {save_path.resolve()}")
            return {"status": "success", "message": f"File saved as {safe_filename}", "path": str(save_path)}
        except IOError as e:
            log.error(f"Upload failed: Could not write to file {save_path.resolve()}. Error: {e}", exc_info=True)
            # Re-raise as a generic exception to be caught by the main handler
            raise e

    return await loop.run_in_executor(None, write_file)