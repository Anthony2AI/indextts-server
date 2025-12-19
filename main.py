# src/main.py
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .mcp_models import (Context, Error, FunctionCall, FunctionDefinition,
                         FunctionResult, MCPMessage)
from .tts_wrapper import (get_server_logs_impl, list_available_voices_impl,
                          list_pretrained_models_impl, text_to_speech_impl,
                          tts_manager, voice_conversion_impl, upload_voice_sample_impl)

from pathlib import Path

from .log_config import setup_logging

# Configure logging before anything else
setup_logging()

log = logging.getLogger(__name__)

# --- Paths ---
# This ensures paths are correct regardless of the working directory
PROJECT_ROOT = Path(__file__).parent.parent


# --- FastAPI Lifespan Events ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown events for the FastAPI application."""
    log.info("Server starting up...")
    log.info("Loading IndexTTS2 model... (This may take a while on first run)")
    # Use absolute paths to be robust
    model_dir = PROJECT_ROOT / "checkpoints"
    cfg_path = model_dir / "config.yaml"
    try:
        tts_manager.load_model(model_dir=str(model_dir), cfg_path=str(cfg_path))
        log.info(f"Model loaded successfully. Sample rate: {tts_manager.model.cfg.s2mel['preprocess_params']['sr']}Hz")
    except Exception as e:
        log.error(f"FATAL: Failed to load TTS model on startup from '{model_dir}': {e}", exc_info=True)
        # You might want to exit the application if the model fails to load
        # import sys; sys.exit(1)
    yield
    log.info("Server shutting down...")


app = FastAPI(lifespan=lifespan)

# --- MCP Function Definitions ---

SERVER_CONTEXT = Context(functions=[
    FunctionDefinition(
        name="text_to_speech",
        description="Converts text to speech using a preset voice from a reference audio file.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to be converted to speech."},
                "reference_voice_filename": {"type": "string", "description": "The audio filename to use as a voice reference. Get a list from `list_available_voices`."},
                "emo_text": {"type": "string", "description": "Optional: A short text to describe the desired emotion (e.g., 'excited', 'sad')."},
                "emo_audio_b64": {"type": "string", "description": "Optional: Base64 encoded WAV audio to use as an emotion reference."},
                "emo_vector": {
                    "type": "array",
                    "description": "Optional: An 8-float list for direct emotion control. Order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm].",
                    "items": {"type": "number"}
                },
            },
            "required": ["text", "reference_voice_filename"],
        },
    ),
    FunctionDefinition(
        name="voice_conversion",
        description="Zero-shot voice cloning. Reads text using the voice from a provided reference audio.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to be read."},
                "reference_audio_b64": {"type": "string", "description": "Base64 encoded WAV audio of the target voice (3-10 seconds)."},
                "emo_text": {"type": "string", "description": "Optional: A short text to describe the desired emotion (e.g., 'excited', 'sad')."},
                "emo_audio_b64": {"type": "string", "description": "Optional: Base64 encoded WAV audio to use as an emotion reference."},
                "emo_vector": {
                    "type": "array",
                    "description": "Optional: An 8-float list for direct emotion control. Order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm].",
                    "items": {"type": "number"}
                },
            },
            "required": ["text", "reference_audio_b64"],
        },
    ),
    FunctionDefinition(
        name="list_available_voices",
        description="Lists all available, pre-configured reference audio filenames for voice cloning.",
        parameters={"type": "object", "properties": {}},
    ),
    FunctionDefinition(
        name="list_pretrained_models",
        description="Lists all officially available pre-trained models for download.",
        parameters={"type": "object", "properties": {}},
    ),
    FunctionDefinition(
        name="get_server_logs",
        description="Retrieves the last N lines from the server's log file.",
        parameters={
            "type": "object",
            "properties": {
                "lines": {"type": "integer", "description": "The number of recent lines to retrieve.", "default": 100},
            },
        },
    ),
    FunctionDefinition(
        name="upload_voice_sample",
        description="Uploads a new voice sample file to the server's 'examples' directory.",
        parameters={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "The desired filename for the audio on the server (e.g., 'my_voice.wav')."},
                "audio_b64": {"type": "string", "description": "Base64 encoded WAV audio data."},
            },
            "required": ["filename", "audio_b64"],
        },
    ),
])

# --- WebSocket Endpoint ---

@app.websocket("/v1/mcp")
async def websocket_endpoint(websocket: WebSocket):
    """Main MCP WebSocket endpoint."""
    await websocket.accept()
    log.info(f"MCP client connected from {websocket.client.host}")

    # 1. Send server context upon connection
    # Use the manual dictionary method for robustness
    context_dict = {"context": SERVER_CONTEXT.model_dump(by_alias=True)}
    await websocket.send_json(context_dict)
    log.info("Sent server context to client.")

    try:
        while True:
            # 2. Wait for incoming function calls
            data = await websocket.receive_json()
            
            try:
                message = MCPMessage.model_validate(data)
                if not message.function_call:
                    continue

                call = message.function_call
                call_args_for_log = call.args.copy()
                if "reference_audio_b64" in call_args_for_log and isinstance(call_args_for_log["reference_audio_b64"], str):
                    call_args_for_log["reference_audio_b64"] = f"[Base64 data, length: {len(call_args_for_log['reference_audio_b64'])}]"
                if "emo_audio_b64" in call_args_for_log and isinstance(call_args_for_log["emo_audio_b64"], str):
                    call_args_for_log["emo_audio_b64"] = f"[Base64 data, length: {len(call_args_for_log['emo_audio_b64'])}]"
                if "audio_b64" in call_args_for_log and isinstance(call_args_for_log["audio_b64"], str):
                    call_args_for_log["audio_b64"] = f"[Base64 data, length: {len(call_args_for_log['audio_b64'])}]"
                
                log.info(f"Received function call '{call.name}' with args: {call_args_for_log}")
                
                raw_result = None
                if call.name == "text_to_speech":
                    raw_result = await text_to_speech_impl(
                        text=call.args["text"],
                        reference_voice_filename=call.args["reference_voice_filename"],
                        emo_text=call.args.get("emo_text"),
                        emo_audio_b64=call.args.get("emo_audio_b64"),
                        emo_vector=call.args.get("emo_vector"),
                    )
                elif call.name == "voice_conversion":
                    raw_result = await voice_conversion_impl(
                        text=call.args["text"],
                        reference_audio_b64=call.args["reference_audio_b64"],
                        emo_text=call.args.get("emo_text"),
                        emo_audio_b64=call.args.get("emo_audio_b64"),
                        emo_vector=call.args.get("emo_vector"),
                    )
                elif call.name == "list_available_voices":
                    raw_result = await list_available_voices_impl()
                elif call.name == "list_pretrained_models":
                    raw_result = await list_pretrained_models_impl()
                elif call.name == "get_server_logs":
                    raw_result = await get_server_logs_impl(
                        lines=call.args.get("lines", 100)
                    )
                elif call.name == "upload_voice_sample":
                    raw_result = await upload_voice_sample_impl(
                        filename=call.args["filename"],
                        audio_b64=call.args["audio_b64"],
                    )
                else:
                    raise ValueError(f"Function '{call.name}' not found.")

                # --- FINAL WORKING SOLUTION ---
                # 1. Manually serialize complex results to a JSON string.
                result_str = json.dumps(raw_result)
                # 2. Manually build the response dictionary, bypassing Pydantic models for sending.
                response_dict = {
                    "functionResult": {
                        "id": call.id,
                        "result": result_str
                    }
                }
                # 3. Send the dictionary using send_json.
                await websocket.send_json(response_dict)
                log.info(f"Sent result for function call '{call.name}'")

            except (ValueError, KeyError) as e:
                log.warning(f"Invalid request from client: {e}", exc_info=True)
                error_response = {"error": {"message": str(e), "code": "INVALID_ARGUMENT"}}
                await websocket.send_json(error_response)
            except Exception as e:
                log.error(f"An unexpected error occurred: {e}", exc_info=True)
                error_response = {"error": {"message": f"Internal Server Error: {e}", "code": "INTERNAL_ERROR"}}
                await websocket.send_json(error_response)

    except WebSocketDisconnect:
        log.info(f"MCP client {websocket.client.host} disconnected.")
    except Exception as e:
        log.error(f"An unhandled error in the WebSocket connection: {e}", exc_info=True)
