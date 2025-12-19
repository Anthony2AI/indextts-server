# src/test_main.py
# This is a lightweight, model-free version of main.py for testing communication.
import json
import logging
from contextlib import asynccontextmanager
import asyncio
import base64 # Added
from pathlib import Path # Added

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

# We use the same models, but do NOT import the heavy tts_wrapper
from .mcp_models import (
    Context,
    Error,
    FunctionCall,
    FunctionDefinition,
    FunctionResult,
    MCPMessage,
)

from .log_config import setup_logging

# Configure logging before anything else
setup_logging()

log = logging.getLogger(__name__)

# --- Paths --- (Added)
PROJECT_ROOT = Path(__file__).parent.parent
MOCK_REAL_AUDIO_PATH = PROJECT_ROOT / "examples" / "voice_01.wav"

# --- Pre-load Mock Audio (Added) ---
MOCK_AUDIO_B64 = ""
if MOCK_REAL_AUDIO_PATH.is_file():
    try:
        with open(MOCK_REAL_AUDIO_PATH, "rb") as f:
            MOCK_AUDIO_B64 = base64.b64encode(f.read()).decode('utf-8')
        log.info(f"Loaded real audio for mock responses from: {MOCK_REAL_AUDIO_PATH}")
    except Exception as e:
        log.error(f"Failed to load real audio for mock responses: {e}")
else:
    log.warning(f"Mock audio file not found at: {MOCK_REAL_AUDIO_PATH}. Using empty string for mock audio.")


# --- Mock Implementations ---
# These functions simulate the real backend, but return hardcoded data instantly.

async def mock_list_available_voices_impl() -> list[str]:
    log.info("MOCK: Called list_available_voices_impl")
    return [f"mock_voice_{i + 1}.wav" for i in range(5)]


async def mock_text_to_speech_impl(text: str, reference_voice_filename: str) -> str:
    log.info(f"MOCK: Called text_to_speech_impl with text: '{text}' and voice: '{reference_voice_filename}'")
    return MOCK_AUDIO_B64


async def mock_voice_conversion_impl(text: str, reference_audio_b64: str) -> str:
    log.info(f"MOCK: Called voice_conversion_impl with text: '{text}' and b64_len: {len(reference_audio_b64)}")
    return MOCK_AUDIO_B64



async def mock_get_server_logs_impl(lines: int) -> str:
    log.info(f"MOCK: Called get_server_logs_impl for {lines} lines")
    return f"--- MOCK SERVER LOGS ---\nLine 1: Server is running.\nLine 2: You requested {lines} lines.\n--- END MOCK LOGS ---"


async def mock_list_pretrained_models_impl() -> list[dict]:
    log.info("MOCK: Called list_pretrained_models_impl")
    return [{"name": "mock/model-1", "description": "A fake model for testing", "language": "en"}]


# --- FastAPI Lifespan Events (Simplified) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown events for the FastAPI application."""
    log.info("Mock server starting up...")
    # No model loading needed
    yield
    log.info("Mock server shutting down...")


app = FastAPI(lifespan=lifespan)

# --- MCP Function Definitions (Copied from main.py) ---
SERVER_CONTEXT = Context(
    functions=[
        FunctionDefinition(
            name="text_to_speech",
            description="Converts text to speech using a preset voice from a reference audio file.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to be converted to speech."},
                    "reference_voice_filename": {"type": "string","description": "The audio filename to use as a voice reference. Get a list from `list_available_voices`."},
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
                    "reference_audio_b64": {"type": "string",
                                            "description": "Base64 encoded WAV audio of the target voice (3-10 seconds)."},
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
    ]
)

# --- WebSocket Endpoint ---
@app.websocket("/v1/mcp")
async def websocket_endpoint(websocket: WebSocket):
    """Main MCP WebSocket endpoint."""
    await websocket.accept()
    log.info(f"MCP client connected from {websocket.client.host}")

    # 1. Send server context upon connection
    context_dict = {"context": SERVER_CONTEXT.model_dump(by_alias=True)}
    await websocket.send_json(context_dict)
    log.info("Sent server context to client.")

    try:
        while True:
            data = await websocket.receive_json()
            
            try:
                message = MCPMessage.model_validate(data)
                if not message.function_call:
                    continue

                call = message.function_call
                log.info(f"Received function call '{call.name}' with args: {call.args}")
                
                raw_result = None
                if call.name == "text_to_speech":
                    raw_result = await mock_text_to_speech_impl(
                        text=call.args["text"],
                        reference_voice_filename=call.args["reference_voice_filename"],
                    )
                elif call.name == "voice_conversion":
                    raw_result = await mock_voice_conversion_impl(
                        text=call.args["text"],
                        reference_audio_b64=call.args["reference_audio_b64"],
                    )
                elif call.name == "list_available_voices":
                    raw_result = await mock_list_available_voices_impl()
                elif call.name == "list_pretrained_models":
                    raw_result = await mock_list_pretrained_models_impl()
                elif call.name == "get_server_logs":
                    raw_result = await mock_get_server_logs_impl(
                        lines=call.args.get("lines", 100)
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