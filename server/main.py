# server.py


import asyncio
import websockets
import numpy as np
import signal
import sys
import os
import multiprocessing
from multiprocessing import Queue
import time
import json
import queue as std_queue # Standard queue
import logging
import datetime
from typing import Union

from cpu_processor import cpu_worker # Assuming these are in the same directory or PYTHONPATAH
from gpu_processor import gpu_worker

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

import config

# --- Setup Logging ---
logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)

# --- Global State for Interview and Processes ---
interview_active = False
interview_start_timestamp_unix: float | None = None
cpu_process_global: multiprocessing.Process | None = None
gpu_process_global: multiprocessing.Process | None = None

# --- Multiprocessing Queues (Initialized when processes start) ---
audio_input_queue: Union[Queue, None] = None
transcription_output_queue: Union[Queue, None] = None
gpu_input_queue: Union[Queue, None] = None
gpu_output_queue: Union[Queue, None] = None

# WebSocket clients and UI update queue
clients = {} 
ui_update_queue = asyncio.Queue()
ui_clients = set()
ui_client_types = {}
interviewer_emotion_analysis_enabled = True # Default, can be changed by UI

# --- UI Update Helper Functions ---
async def send_ui_update(data_type: str, content: dict):
    if content is None: logger.warning(f"Attempting send None content for {data_type}"); return
    try: ui_update_queue.put_nowait({"type": data_type, "payload": content})
    except asyncio.QueueFull: logger.warning(f"UI update Q full, dropping {data_type}.")
    except Exception as e: logger.error(f"Error putting UI update on Q: {e}", exc_info=True)

async def print_header_ui(title: str, width: int = 80, color: str = 'BLUE'):
    await send_ui_update("header", {"title": title, "color": color, "width": width})
async def print_merged_groups_ui(merged_groups: list):
    if not merged_groups: return
    await send_ui_update("merged_groups", {"groups": merged_groups})
async def print_generated_questions_ui(history: list):
    if not history: return
    await send_ui_update("generated_questions", {"history": history})
async def print_evaluation_ui(evaluation_payload: dict):
    if not evaluation_payload or not evaluation_payload.get("text"): return
    text = evaluation_payload["text"].strip()
    if text in ["[Evaluation skipped: Insufficient context (need previous group and candidate response dialogue)].", "[Evaluation result was empty.]", "[Evaluation Error: LLM model not loaded in worker]"]: return
    await send_ui_update("evaluation", evaluation_payload) # Send the whole payload {id, text}
async def print_transcript_ui(device_type: str, transcript: str):
    if transcript in ["[No speech detected]", "[Speech too short]", "[Transcription Error]"] or not transcript.strip(): return
    timestamp = time.strftime("%H:%M:%S")
    await send_ui_update("transcript", {"device_type": device_type, "transcript": transcript, "timestamp": timestamp})
async def print_connection_status_ui(device_type: str, status: str):
    await send_ui_update("connection_status", {"device_type": device_type, "status": status})
async def print_detection_ui(device_type: str, detection_type: str, label: str, timestamp: str | None = None):
    display_type = detection_type.replace('_', ' ').title()
    timestamp_str = timestamp if timestamp else time.strftime("%H:%M:%S")
    await send_ui_update("detection", {"device_type": device_type, "detection_type": display_type, "label": label, "timestamp": timestamp_str})

async def serve_html(file_path: str):
    try:
        with open(file_path, "r", encoding='utf-8') as f: return HTMLResponse(content=f.read())
    except FileNotFoundError:
        logger.error(f"HTML file not found: {file_path}")
        return HTMLResponse(content=f"<h1>Error: {file_path} not found.</h1>", status_code=404)
    except Exception as e:
        logger.error(f"Error reading HTML file {file_path}: {e}", exc_info=True)
        return HTMLResponse(content=f"<h1>Error reading HTML file</h1><p>Details: {e}</p>", status_code=500)

# --- Worker Process Management ---
async def start_interview_processes():
    global interview_active, cpu_process_global, gpu_process_global
    global audio_input_queue, transcription_output_queue, gpu_input_queue, gpu_output_queue
    global interviewer_emotion_analysis_enabled, interview_start_timestamp_unix

    if interview_active:
        logger.warning("Attempted to start interview processes, but interview is already active.")
        await send_ui_update("server_message", {"message": "Interview is already active."})
        await send_ui_update("interview_status", {"active": True, "message": "Interview already active."})
        return

    logger.info("Starting interview processes...")
    # Initialize queues for this session
    audio_input_queue = Queue()
    transcription_output_queue = Queue()
    gpu_input_queue = Queue()
    gpu_output_queue = Queue()
    
    try:
        cpu_process_global = multiprocessing.Process(target=cpu_worker, args=(audio_input_queue, transcription_output_queue), name="CPU_Worker")
        cpu_process_global.start()
        logger.info(f"CPU worker process started with PID: {cpu_process_global.pid}")

        gpu_process_global = multiprocessing.Process(target=gpu_worker, args=(gpu_input_queue, gpu_output_queue), name="GPU_Worker")
        gpu_process_global.start()
        logger.info(f"GPU worker process started with PID: {gpu_process_global.pid}")
        
        await asyncio.sleep(2)

        if gpu_input_queue:
            gpu_input_queue.put_nowait(("start_interview_session", None))
            gpu_input_queue.put_nowait(("set_config", {"emotion_analysis": interviewer_emotion_analysis_enabled}))

        interview_active = True
        interview_start_timestamp_unix = time.time()
        logger.info(f"Interview session started at {interview_start_timestamp_unix}.")
        await send_ui_update("server_message", {"message": f"Interview started. CPU PID: {cpu_process_global.pid}, GPU PID: {gpu_process_global.pid}"})
        await send_ui_update("interview_status", {"active": True, "message": "Interview started.", "initial_emotion_pref": interviewer_emotion_analysis_enabled})

    except Exception as e:
        logger.error(f"Failed to start interview processes: {e}", exc_info=True)
        await send_ui_update("server_message", {"message": f"Error starting interview: {e}"})
        await send_ui_update("interview_status", {"active": False, "message": f"Failed to start: {e}"})
        await stop_interview_processes(generate_report=False)


async def stop_interview_processes(generate_report=True):
    global interview_active, cpu_process_global, gpu_process_global
    global audio_input_queue, transcription_output_queue, gpu_input_queue, gpu_output_queue

    if not interview_active and not (cpu_process_global and cpu_process_global.is_alive()) and not (gpu_process_global and gpu_process_global.is_alive()):
        logger.info("Interview processes already stopped or never started.")
        await send_ui_update("interview_status", {"active": False, "message": "Interview already inactive."})
        return

    logger.info("Stopping interview processes...")
    
    if generate_report and gpu_input_queue and interview_active:
        logger.info("Requesting final report from GPU worker...")
        try:
            gpu_input_queue.put_nowait(("compile_report_and_end_session", None))
        except Exception as e:
            logger.error(f"Error sending compile_report signal to GPU: {e}", exc_info=True)
    
    interview_active = False

    if audio_input_queue:
        try: audio_input_queue.put_nowait(None)
        except Exception as e: logger.error(f"Error sending None to audio_input_queue: {e}", exc_info=True)
    if gpu_input_queue:
        try: gpu_input_queue.put_nowait(None)
        except Exception as e: logger.error(f"Error sending None to gpu_input_queue: {e}", exc_info=True)

    await asyncio.sleep(1)

    processes_to_join = {"CPU": cpu_process_global, "GPU": gpu_process_global}
    for name, proc in processes_to_join.items():
        if proc and proc.is_alive():
            logger.info(f"Attempting to join {name} process {proc.pid}...")
            try:
                await asyncio.to_thread(proc.join, timeout=10)
                if proc.is_alive():
                    logger.warning(f"{name} process {proc.pid} did not join gracefully, terminating.")
                    await asyncio.to_thread(proc.terminate)
                    await asyncio.to_thread(proc.join, timeout=2)
                else:
                    logger.info(f"{name} process {proc.pid} joined.")
            except Exception as e:
                 logger.error(f"Exception during {name} process join/terminate: {e}", exc_info=True)
        proc = None

    if name == "CPU": cpu_process_global = None
    elif name == "GPU": gpu_process_global = None

    queues_to_close_and_clear = [
        ("audio_input_queue", audio_input_queue),
        ("transcription_output_queue", transcription_output_queue),
        ("gpu_input_queue", gpu_input_queue),
        ("gpu_output_queue", gpu_output_queue)
    ]
    for q_name, q_obj in queues_to_close_and_clear:
        if q_obj:
            try:
                while not q_obj.empty(): q_obj.get_nowait()
            except (std_queue.Empty, EOFError, BrokenPipeError): pass
            except Exception as e: logger.error(f"Error draining queue {q_name}: {e}", exc_info=True)
            try: q_obj.close()
            except Exception as e: logger.error(f"Error closing queue {q_name}: {e}", exc_info=True)
            globals()[q_name] = None 
            
    logger.info("Interview processes and queues stopped and cleaned up.")
    await send_ui_update("server_message", {"message": "Interview session ended and resources released."})
    await send_ui_update("interview_status", {"active": False, "message": "Interview ended."})


async def save_interview_report(report_data: dict):
    reports_dir = "interview_reports"
    os.makedirs(reports_dir, exist_ok=True)
    filename_ts = report_data.get("interview_id", time.strftime("%Y%m%d_%H%M%S"))
    filepath = os.path.join(reports_dir, f"interview_report_{filename_ts}.json")
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=4, ensure_ascii=False)
        logger.info(f"Interview report saved to {filepath}")
        await send_ui_update("server_message", {"message": f"Interview report saved: {filepath}"})
    except Exception as e:
        logger.error(f"Failed to save interview report: {e}", exc_info=True)
        await send_ui_update("server_message", {"message": f"Error saving report: {e}"})

# --- Audio WebSocket Handler ---
async def handle_audio(websocket: websockets.WebSocketServerProtocol):
    device_type = None
    try:
        device_type = str(await websocket.recv())
        if device_type not in ["Interviewer", "Interviewee"]:
             logger.warning(f"Rejected audio connection: unknown device type {device_type}")
             await websocket.close(code=1003, reason=f"Unknown device type: {device_type}")
             return
    except Exception as e:
        logger.error(f"Error receiving initial device type: {e}", exc_info=True)
        return

    logger.info(f"Audio connection established for: {device_type}")
    clients[device_type] = websocket
    await print_connection_status_ui(device_type, "connected")

    try:
        while True:
            message = await websocket.recv()
            if not interview_active and not (isinstance(message, str) and ("EMOTION:" in message or "TONE:" in message)):
                if isinstance(message, bytes):
                    continue 
            
            if isinstance(message, str):
                if message.startswith("EMOTION:"):
                    _, label = message.split(":", 1); label = label.strip()
                    await print_detection_ui(device_type, "emotion", label)
                    if interview_active and gpu_input_queue:
                        try: gpu_input_queue.put_nowait(("detection", (device_type, "emotion", label)))
                        except std_queue.Full: logger.warning(f"GPU Q full, dropping emotion for {device_type}.")
                elif message.startswith("TONE:"):
                    _, label = message.split(":", 1); label = label.strip()
                    await print_detection_ui(device_type, "audio_tone", label)
                    if interview_active and gpu_input_queue:
                        try: gpu_input_queue.put_nowait(("detection", (device_type, "audio_tone", label)))
                        except std_queue.Full: logger.warning(f"GPU Q full, dropping tone for {device_type}.")

            elif isinstance(message, bytes):
                if interview_active and audio_input_queue:
                    data = np.frombuffer(message, dtype=np.float32)
                    try: audio_input_queue.put_nowait(("audio", (device_type, data)))
                    except std_queue.Full: logger.warning(f"Audio input Q full, dropping chunk for {device_type}.")
    except websockets.exceptions.ConnectionClosedOK: logger.info(f"Audio connection closed for {device_type} (OK).")
    except websockets.exceptions.ConnectionClosedError as e: logger.warning(f"Audio connection closed for {device_type} (Error: {e}).")
    except asyncio.CancelledError: logger.info(f"Audio connection handler cancelled for {device_type}.")
    except Exception as e:
        logger.error(f"Error in handle_audio for {device_type}: {e}", exc_info=True)
    finally:
        if device_type and audio_input_queue:
            try: audio_input_queue.put_nowait(("finalize", device_type))
            except Exception as e: logger.error(f"Error sending finalize for {device_type}: {e}", exc_info=True)
        if device_type and device_type in clients: del clients[device_type]
        await print_connection_status_ui(device_type, "disconnected")


# --- FastAPI App ---
fastapi_app = FastAPI()
fastapi_app.mount("/static", StaticFiles(directory="static"), name="static")
@fastapi_app.get("/interviewer", response_class=HTMLResponse)
async def get_interviewer_homepage(request: Request): return await serve_html("static/interviewer_ui.html")
@fastapi_app.get("/interviewee", response_class=HTMLResponse)
async def get_interviewee_homepage(request: Request): return await serve_html("static/interviewee_ui.html")
@fastapi_app.get("/", response_class=HTMLResponse)
async def get_root(request: Request): return RedirectResponse(url="/interviewer")

@fastapi_app.websocket("/ws_ui")
async def websocket_ui_endpoint(websocket: WebSocket):
    global interviewer_emotion_analysis_enabled
    await websocket.accept()
    ui_clients.add(websocket)
    ui_client_types[websocket] = 'unknown'
    logger.info(f"UI client connected. Total UI clients: {len(ui_clients)}")

    try:
        while True:
            message_str = await websocket.receive_text()
            try:
                message = json.loads(message_str)
                msg_type = message.get("type")
                msg_payload = message.get("payload")

                if msg_type == 'ui_type':
                    if msg_payload in ['Interviewer', 'Interviewee']:
                        ui_client_types[websocket] = msg_payload
                        logger.info(f"UI client {websocket.client} ID as: {msg_payload}")
                
                elif msg_type == 'get_interview_status':
                    await websocket.send_json({"type": "interview_status", "payload": {"active": interview_active, "message": "Current status.", "initial_emotion_pref": interviewer_emotion_analysis_enabled if interview_active else None}})

                elif msg_type == 'start_interview':
                    if ui_client_types.get(websocket) == 'Interviewer':
                        await start_interview_processes()
                
                elif msg_type == 'end_interview':
                    if ui_client_types.get(websocket) == 'Interviewer':
                        await stop_interview_processes(generate_report=True)

                elif msg_type == 'dig_deeper':
                    if ui_client_types.get(websocket) == 'Interviewer' and interview_active and gpu_input_queue and isinstance(msg_payload, str):
                        logger.info(f"UI requested 'Dig Deeper' for evaluation ID: {msg_payload}")
                        try:
                            gpu_input_queue.put_nowait(("dig_deeper", msg_payload))
                        except std_queue.Full:
                            logger.warning("GPU Q full, cannot send 'dig_deeper' request.")
                        except Exception as e:
                            logger.error(f"Error sending 'dig_deeper' request to GPU Q: {e}", exc_info=True)

                elif msg_type == 'update_topic_list':
                    if ui_client_types.get(websocket) == 'Interviewer' and interview_active and gpu_input_queue:
                        if isinstance(msg_payload, dict):
                            logger.info(f"UI requested topic list update: {msg_payload}")
                            try:
                                gpu_input_queue.put_nowait(("ui_topic_update", msg_payload))
                            except std_queue.Full:
                                logger.warning("GPU Q full, cannot send topic list update.")
                            except Exception as e:
                                logger.error(f"Error sending topic list update to GPU Q: {e}", exc_info=True)

                elif msg_type == 'set_emotion_analysis' and ui_client_types.get(websocket) == 'Interviewer':
                    if isinstance(msg_payload, bool):
                        interviewer_emotion_analysis_enabled = msg_payload
                        logger.info(f"Interviewer UI set emotion analysis to: {interviewer_emotion_analysis_enabled}")
                        if interview_active and gpu_input_queue:
                            try:
                                gpu_input_queue.put_nowait(("set_config", {"emotion_analysis": interviewer_emotion_analysis_enabled}))
                                logger.info("Sent emotion analysis config to GPU Q.")
                            except std_queue.Full: logger.warning("GPU Q full, cannot send emotion config.")
                
                elif msg_type == 'interviewer_suggestion' and ui_client_types.get(websocket) == 'Interviewer':
                    if interview_active and gpu_input_queue:
                        if isinstance(msg_payload, str) and msg_payload.strip():
                            try:
                                gpu_input_queue.put_nowait(("interviewer_suggestion", msg_payload.strip()))
                            except Exception as e: logger.error(f"Error sending suggestion: {e}", exc_info=True)
                    elif not interview_active :
                        await send_ui_update("server_message", {"message": "Cannot send suggestion, interview not active."})

            except json.JSONDecodeError: logger.warning(f"Non-JSON msg from UI {websocket.client}: {message_str}")
            except Exception as e: logger.error(f"Error processing UI msg from {ui_client_types.get(websocket,'unknown')}: {e}", exc_info=True)

    except (websockets.exceptions.ConnectionClosed, WebSocketDisconnect): logger.info(f"UI client {websocket.client} disconnected.")
    except asyncio.CancelledError: logger.info(f"UI websocket for {websocket.client} cancelled.")
    finally:
        if websocket in ui_clients: ui_clients.remove(websocket)
        if websocket in ui_client_types: del ui_client_types[websocket]
        logger.info(f"UI client disconnected. Total UI clients: {len(ui_clients)}")


# --- UI Broadcast Task ---
async def broadcast_ui_updates():
    logger.info("UI broadcast task started.")
    while True:
        try:
            message = await ui_update_queue.get()
            disconnected_clients = set()
            for client in list(ui_clients):
                try: await client.send_json(message)
                except Exception: disconnected_clients.add(client)
            for client in disconnected_clients:
                if client in ui_clients: ui_clients.remove(client)
                if client in ui_client_types: del ui_client_types[client]
            ui_update_queue.task_done()
        except asyncio.CancelledError: logger.info("UI broadcast task cancelled."); break
        except Exception as e: logger.error(f"Error in UI broadcast task: {e}", exc_info=True); await asyncio.sleep(1)


# --- Handle Worker Output ---
async def handle_worker_output(item):
    if item is None: logger.warning("Worker output handler received None."); return
    if not isinstance(item, tuple) or len(item) < 1:
        logger.error(f"Malformed item from worker Q: {item}")
        return

    result_type, data = item[0], item[1] if len(item) > 1 else None

    try:
        if result_type == "transcript":
            if isinstance(data, tuple) and len(data) == 2:
                device_type, transcript = data
                await print_transcript_ui(device_type, transcript)
                if interview_active and gpu_input_queue and transcript and transcript.strip() and transcript not in ["[No speech detected]", "[Speech too short]", "[Transcription Error]"]:
                    try: gpu_input_queue.put_nowait(("transcript", (device_type, transcript)))
                    except std_queue.Full: logger.warning(f"GPU Q full, dropping transcript for {device_type}.")

        elif result_type == "interview_report":
            if isinstance(data, dict):
                await save_interview_report(data)

        elif result_type == "topics_update":
            if isinstance(data, list): # data is a list of newly covered topic strings
                logger.info(f"Received topic coverage update: {data}")
                await send_ui_update("topics_update", {"covered_topics": data})
                

        elif result_type == "topics_full_update":
            if isinstance(data, dict): # data is the full {'topic': bool} mapping
                logger.info(f"Received full topic list sync: {data}")
                await send_ui_update("topics_full_update", {"topics": data})
        
        elif result_type == "initial_emotion_pref_on_start":
            logger.info(f"GPU worker confirmed initial emotion analysis state for new interview: {data}")

        elif result_type == "merged_groups":
            if isinstance(data, list): await print_merged_groups_ui(data)
        
        elif result_type == "generated_questions":
            if isinstance(data, list): await print_generated_questions_ui(data)
        
        elif result_type == "evaluation":
            if isinstance(data, dict): await print_evaluation_ui(data)
        
        elif result_type == "server_message":
            if isinstance(data, str): await send_ui_update("server_message", {"message": f"Worker: {data}"})
        
        else:
            logger.warning(f"Rcvd unknown result type from worker: {result_type}")
    except Exception as e:
        logger.error(f"Error handling worker output item ({result_type}): {e}", exc_info=True)


# --- Read from Queues ---
async def read_from_queue_if_exists(q_getter_func, queue_name: str):
    logger.info(f"Async task 'read_from_{queue_name}_queue' started.")
    while True:
        try:
            current_q = q_getter_func() 
            if current_q:
                try:
                    item = await asyncio.to_thread(current_q.get, timeout=1.0) 
                    await handle_worker_output(item)
                except std_queue.Empty:
                    await asyncio.sleep(0.01)
                    continue
                except (EOFError, BrokenPipeError):
                    logger.warning(f"Queue {queue_name} seems closed/broken. Reader will pause.")
                    await asyncio.sleep(5)
                    continue
            else:
                await asyncio.sleep(1)

        except asyncio.CancelledError:
            logger.info(f"'read_from_{queue_name}_queue' task cancelled.")
            break
        except Exception as e:
            logger.error(f"Error reading from {queue_name} queue: {e}", exc_info=True)
            await asyncio.sleep(1)

# --- Main Server Setup ---
async def main_server():
    for path in config.REQUIRED_DIRS:
        try: os.makedirs(path, exist_ok=True)
        except OSError as e: logger.error(f"Error creating dir {path}: {e}", exc_info=True)
    logger.info("Server directories checked/created.")

    broadcaster_task = asyncio.create_task(broadcast_ui_updates(), name="ui_broadcaster_task")
    
    transcription_reader_task = asyncio.create_task(
        read_from_queue_if_exists(lambda: transcription_output_queue, "transcription_output"), 
        name="transcription_reader_task"
    )
    gpu_reader_task = asyncio.create_task(
        read_from_queue_if_exists(lambda: gpu_output_queue, "gpu_output"), 
        name="gpu_output_reader_task"
    )

    uvicorn_config = uvicorn.Config(fastapi_app, host=config.SERVER_HOST, port=config.UI_SERVER_PORT, log_level="warning")
    uvicorn_server = uvicorn.Server(uvicorn_config)
    ui_server_task = asyncio.create_task(uvicorn_server.serve(), name="uvicorn_server_task")
    await asyncio.sleep(0.1)
    
    await print_header_ui("Interview Assistant Server", color='GREEN')
    await send_ui_update("server_message", {"message": "Server is ready. Interviewer can start the session."})

    ws_server_instance = None
    try:
        ws_server_instance = await websockets.serve(handle_audio, config.SERVER_HOST, config.AUDIO_SERVER_PORT)
        logger.info(f"Audio Server listening on ws://{config.SERVER_HOST}:{config.AUDIO_SERVER_PORT}")
        await send_ui_update("server_message", {"message": f"Audio Server listening on ws://{config.SERVER_HOST}:{config.AUDIO_SERVER_PORT}"})
    except OSError as e:
        logger.critical(f"Failed to start Audio Server: {e}", exc_info=True)
        for task in [broadcaster_task, transcription_reader_task, gpu_reader_task, ui_server_task]: task.cancel()
        return 

    logger.info(f"UI Server running on http://{config.SERVER_HOST}:{config.UI_SERVER_PORT}")
    await send_ui_update("server_message", {"message": "Press Ctrl+C in console to exit server."})
    await send_ui_update("server_message", {"message": f"Main Process PID: {os.getpid()}"})

    try:
        await asyncio.gather(
            ui_server_task,
            ws_server_instance.wait_closed() if ws_server_instance else asyncio.sleep(3600), 
            transcription_reader_task, gpu_reader_task, broadcaster_task,
            return_exceptions=False
        )
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Shutdown signal received in main_server...")
    finally:
        logger.info("Main_server initiating final shutdown sequence...")
        if interview_active or (cpu_process_global and cpu_process_global.is_alive()):
            await stop_interview_processes(generate_report=False)

        tasks_to_cancel = [transcription_reader_task, gpu_reader_task, broadcaster_task, ui_server_task]
        if ws_server_instance and hasattr(ws_server_instance, '_serve_task') and ws_server_instance._serve_task and not ws_server_instance._serve_task.done():
            tasks_to_cancel.append(ws_server_instance._serve_task)
        for task in tasks_to_cancel:
            if task and not task.done(): task.cancel()
        await asyncio.gather(*[t for t in tasks_to_cancel if t], return_exceptions=True)
        
        if ws_server_instance and ws_server_instance.is_serving():
            ws_server_instance.close(); await ws_server_instance.wait_closed()
        
        logger.info("Main_server finally: Asyncio event loop finished processing.")


# --- Entry Point ---
if __name__ == "__main__":
    logger.info("Initializing server...")
    
    if sys.platform in ["darwin", "win32"]:
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            try:
                multiprocessing.set_start_method('spawn', force=True)
                logger.info("Multiprocessing start method set to 'spawn'.")
            except RuntimeError as e:
                logger.warning(f"Could not set start_method to 'spawn': {e}. Using default.")

    try:
        asyncio.run(main_server())
    except KeyboardInterrupt:
        logger.info("Main application received KeyboardInterrupt. Exiting.")
    finally:
        logger.info("Main application cleanup: ensuring any running worker processes are handled.")
        if cpu_process_global and cpu_process_global.is_alive():
            cpu_process_global.terminate(); cpu_process_global.join(timeout=1)
        if gpu_process_global and gpu_process_global.is_alive():
            gpu_process_global.terminate(); gpu_process_global.join(timeout=1)
        
        logger.info("Server application shutdown complete.")
        sys.exit(0)