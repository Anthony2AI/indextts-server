# src/test_client.py
import asyncio
import base64
import json
import uuid
from pathlib import Path

import websockets

# IMPORTANT: Make sure this URI is correct for your testing environment.
# Use "ws://127.0.0.1:8000/v1/mcp" for local testing with test_main.py
# Use your cloud server IP for production testing with main.py
# URI = "ws://127.0.0.1:8000/v1/mcp"
URI = "ws://14.18.188.234:1009/v1/mcp"

TEXT_TO_SYNTHESIZE = "hi 大家好，听听我的声音，还可以么？自然么？客户端应该能成功连接到您的云端服务器，并正确地执行所有API调用，包括获取音色列表、进行语音合成和转换，并最终获取服务器日志。."
OUTPUT_TTS_FILENAME = "test_output_tts.wav"
OUTPUT_VC_FILENAME = "test_output_vc.wav"
REFERENCE_VC_AUDIO_PATH = Path("examples/voice_02.wav")  # Relative to project root


async def main():
    """Connects to the server, lists voices, and runs TTS and Voice Conversion tests."""
    print(f"Connecting to server at {URI}...")
    async with websockets.connect(URI) as websocket:
        print("Connection established.")

        # 1. Receive and print server context
        context_message_str = await websocket.recv()
        print("\n<-- Received Server Context:")
        context_message = json.loads(context_message_str)
        print(json.dumps(context_message, indent=2))

        # 2. Call 'list_available_voices'
        call_id_voices = str(uuid.uuid4())
        list_voices_payload = {
            "functionCall": {
                "id": call_id_voices,
                "name": "list_available_voices",
                "args": {}
            }
        }
        print("\n--> Calling 'list_available_voices'...")
        await websocket.send(json.dumps(list_voices_payload))

        response_voices_str = await websocket.recv()
        response_data_voices = json.loads(response_voices_str)
        print("\n<-- Received 'list_available_voices' Result:")
        print(json.dumps(response_data_voices, indent=2))

        # Manually parse the JSON string in the 'result' field
        result_str = response_data_voices.get("functionResult", {}).get("result")
        available_voices = []
        if result_str:
            try:
                available_voices = json.loads(result_str)
            except (json.JSONDecodeError, TypeError):
                print(f"\nERROR: Failed to parse 'available_voices' from result string: {result_str}")

        if not isinstance(available_voices, list) or not available_voices:
            print("\nERROR: No available voices found on the server. Cannot proceed with TTS test.")
            # Still proceed to VC and logs if TTS test is skipped

        # --- TTS Test (Step 3 & 4) ---
        if available_voices:
            selected_voice = available_voices[0]
            print(f"\nSelected voice for TTS test: {selected_voice}")

            # 3. Call 'text_to_speech'
            call_id_tts = str(uuid.uuid4())
            tts_payload = {
                "functionCall": {"id": call_id_tts, "name": "text_to_speech", "args": {"text": TEXT_TO_SYNTHESIZE,
                                                                                       "reference_voice_filename": selected_voice}}}
            print("\n--> Calling 'text_to_speech'...")
            await websocket.send(json.dumps(tts_payload))

            print("\n<-- Waiting for TTS result (this may take a moment)...")
            response_tts_str = await websocket.recv()
            response_data_tts = json.loads(response_tts_str)

            audio_b64 = None
            tts_result_str = response_data_tts.get("functionResult", {}).get("result")
            if tts_result_str:
                try:
                    audio_b64 = json.loads(tts_result_str)
                except (json.JSONDecodeError, TypeError):
                    print(f"\nERROR: Failed to parse TTS audio_b64 from result string: {tts_result_str}")

            if not audio_b64:
                print("\nERROR: Did not receive TTS audio data in the response.")
            else:
                print("TTS result received.")
                # 4. Decode and save the TTS audio file
                try:
                    audio_bytes = base64.b64decode(audio_b64)
                    with open(OUTPUT_TTS_FILENAME, "wb") as f:
                        f.write(audio_bytes)
                    print(f"\nSUCCESS: TTS Audio saved to '{OUTPUT_TTS_FILENAME}'")
                except Exception as e:
                    print(f"\nERROR: Failed to decode or save TTS audio file: {e}")
        else:
            print("\nSkipping TTS test due to no available voices.")

        # --- Voice Conversion Test (Step 5 & 6) ---
        print("\n--- Starting Voice Conversion Test ---")
        if not REFERENCE_VC_AUDIO_PATH.is_file():
            print(f"\nERROR: Reference audio for VC not found at {REFERENCE_VC_AUDIO_PATH}. Skipping VC test.")
        else:
            try:
                with open(REFERENCE_VC_AUDIO_PATH, "rb") as f:
                    vc_ref_audio_bytes = f.read()
                vc_ref_audio_b64 = base64.b64encode(vc_ref_audio_bytes).decode('utf-8')
                print(f"Loaded reference audio '{REFERENCE_VC_AUDIO_PATH}' for VC.")

                # 5. Call 'voice_conversion'
                call_id_vc = str(uuid.uuid4())
                vc_payload = {
                    "functionCall": {"id": call_id_vc, "name": "voice_conversion", "args": {"text": TEXT_TO_SYNTHESIZE,
                                                                                            "reference_audio_b64": vc_ref_audio_b64}}}
                print("\n--> Calling 'voice_conversion'...")
                await websocket.send(json.dumps(vc_payload))

                print("\n<-- Waiting for Voice Conversion result (this may take a moment)...")
                response_vc_str = await websocket.recv()
                response_data_vc = json.loads(response_vc_str)

                vc_audio_b64 = None
                vc_result_str = response_data_vc.get("functionResult", {}).get("result")
                if vc_result_str:
                    try:
                        vc_audio_b64 = json.loads(vc_result_str)
                    except (json.JSONDecodeError, TypeError):
                        print(f"\nERROR: Failed to parse VC audio_b64 from result string: {vc_result_str}")

                if not vc_audio_b64:
                    print("\nERROR: Did not receive VC audio data in the response.")
                else:
                    print("Voice Conversion result received.")
                    # 6. Decode and save the VC audio file
                    try:
                        vc_audio_bytes = base64.b64decode(vc_audio_b64)
                        with open(OUTPUT_VC_FILENAME, "wb") as f:
                            f.write(vc_audio_bytes)
                        print(f"\nSUCCESS: VC Audio saved to '{OUTPUT_VC_FILENAME}'")
                    except Exception as e:
                        print(f"\nERROR: Failed to decode or save VC audio file: {e}")
            except Exception as e:
                print(f"\nERROR during Voice Conversion test: {e}")
        
        # --- Emotion Control Tests (New Steps) ---
        print("\n--- Starting Emotion Control Tests ---")

        # Test 1: TTS with emo_text
        if available_voices:
            print("\n--> Testing TTS with emo_text='excited'...")
            call_id_emo_tts = str(uuid.uuid4())
            emo_tts_payload = {
                "functionCall": {
                    "id": call_id_emo_tts,
                    "name": "text_to_speech",
                    "args": {
                        "text": "This is great, I am so excited to try this!",
                        "reference_voice_filename": available_voices[0],
                        "emo_text": "very excited and happy"
                    }
                }
            }
            await websocket.send(json.dumps(emo_tts_payload))
            response_emo_tts_str = await websocket.recv()
            response_data_emo_tts = json.loads(response_emo_tts_str)
            audio_b64_emo = json.loads(response_data_emo_tts.get("functionResult", {}).get("result", '""'))
            if audio_b64_emo:
                with open("test_output_tts_excited.wav", "wb") as f:
                    f.write(base64.b64decode(audio_b64_emo))
                print("SUCCESS: Saved TTS with emotion text to 'test_output_tts_excited.wav'")
            else:
                print("ERROR: TTS with emo_text failed.")
        
        # Test 2: VC with emo_vector
        if REFERENCE_VC_AUDIO_PATH.is_file():
            print("\n--> Testing VC with emo_vector (sad)...")
            with open(REFERENCE_VC_AUDIO_PATH, "rb") as f:
                vc_ref_audio_bytes = f.read()
            vc_ref_audio_b64 = base64.b64encode(vc_ref_audio_bytes).decode('utf-8')
            
            call_id_emo_vc = str(uuid.uuid4())
            # Vector for sadness
            sad_vector = [0, 0, 0.8, 0, 0, 0, 0, 0.2]
            emo_vc_payload = {
                "functionCall": {
                    "id": call_id_emo_vc,
                    "name": "voice_conversion",
                    "args": {
                        "text": "I can't believe it's over. I will miss you.",
                        "reference_audio_b64": vc_ref_audio_b64,
                        "emo_vector": sad_vector
                    }
                }
            }
            await websocket.send(json.dumps(emo_vc_payload))
            response_emo_vc_str = await websocket.recv()
            response_data_emo_vc = json.loads(response_emo_vc_str)
            audio_b64_emo_vc = json.loads(response_data_emo_vc.get("functionResult", {}).get("result", '""'))
            if audio_b64_emo_vc:
                with open("test_output_vc_sad.wav", "wb") as f:
                    f.write(base64.b64decode(audio_b64_emo_vc))
                print("SUCCESS: Saved VC with emotion vector to 'test_output_vc_sad.wav'")
            else:
                print("ERROR: VC with emo_vector failed.")

        # --- Upload Voice Sample Test (Step 7 & 8) ---
        # print("\n--- Starting Upload Voice Sample Test ---")
        # UPLOAD_FILENAME = "uploaded_by_client.wav"
        # UPLOAD_SOURCE_PATH = Path("examples/voice_03.wav") # Using a different voice file
        #
        # if not UPLOAD_SOURCE_PATH.is_file():
        #     print(f"\nERROR: Upload source audio not found at {UPLOAD_SOURCE_PATH}. Skipping upload test.")
        # else:
        #     try:
        #         with open(UPLOAD_SOURCE_PATH, "rb") as f:
        #             upload_audio_bytes = f.read()
        #         upload_audio_b64 = base64.b64encode(upload_audio_bytes).decode('utf-8')
        #         print(f"Loaded source audio '{UPLOAD_SOURCE_PATH}' for upload.")
        #
        #         # 7. Call 'upload_voice_sample'
        #         call_id_upload = str(uuid.uuid4())
        #         upload_payload = {
        #             "functionCall": {
        #                 "id": call_id_upload,
        #                 "name": "upload_voice_sample",
        #                 "args": {
        #                     "filename": UPLOAD_FILENAME,
        #                     "audio_b64": upload_audio_b64,
        #                 }
        #             }
        #         }
        #         print("\n--> Calling 'upload_voice_sample'...")
        #         await websocket.send(json.dumps(upload_payload))
        #
        #         print("\n<-- Waiting for Upload Voice Sample result...")
        #         response_upload_str = await websocket.recv()
        #         response_data_upload = json.loads(response_upload_str)
        #
        #         upload_status = None
        #         upload_result_str = response_data_upload.get("functionResult", {}).get("result")
        #         if upload_result_str:
        #             try:
        #                 upload_status = json.loads(upload_result_str)
        #             except (json.JSONDecodeError, TypeError):
        #                 print(f"\nERROR: Failed to parse upload status from result string: {upload_result_str}")
        #
        #         if upload_status and upload_status.get("status") == "success":
        #             print(f"\nSUCCESS: Upload Voice Sample: {upload_status.get('message')}")
        #             print(f"File should be available at: {upload_status.get('path')}")
        #         else:
        #             print(f"\nERROR: Upload Voice Sample failed.")
        #             print(json.dumps(response_data_upload, indent=2))
        #     except Exception as e:
        #         print(f"\nERROR during Upload Voice Sample test: {e}")


        # --- Server Logs Test (Step 9) ---
        call_id_logs = str(uuid.uuid4())
        get_logs_payload = {"functionCall": {"id": call_id_logs, "name": "get_server_logs", "args": {"lines": 20}}}
        print("\n--> Calling 'get_server_logs'...")
        await websocket.send(json.dumps(get_logs_payload))

        print("\n<-- Waiting for server logs...")
        response_logs_str = await websocket.recv()
        response_data_logs = json.loads(response_logs_str)
        
        log_content = None
        logs_result_str = response_data_logs.get("functionResult", {}).get("result")
        if logs_result_str:
            try:
                log_content = json.loads(logs_result_str)
            except (json.JSONDecodeError, TypeError):
                print(f"\nERROR: Failed to parse log_content from result string: {logs_result_str}")

        if log_content:
            print("\n--- SERVER LOGS ---")
            print(log_content)
            print("--- END SERVER LOGS ---")
        else:
            print("\nWARNING: Could not retrieve server logs.")


if __name__ == "__main__":
    print("--- Starting IndexTTS API Test Client ---")
    print(
        f"To run this test, please ensure the server is running, e.g., with:\n  uvicorn src.test_main:app --host 0.0.0.0 --port 8000")
    asyncio.run(main())
    print("\n--- Test Client Finished ---")