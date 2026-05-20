# Client_interviewee.py
import asyncio
import websockets # Ensure this is the correct import
import sounddevice as sd
import numpy as np
import sys
import queue as th_queue
import threading
from threading import Event
import time
import torchvision 
from detector_manager import DetectorManager
import config

torchvision.disable_beta_transforms_warning()
CHUNK_SIZE = 1024
DEVICE_TYPE = "Interviewee"
DETECTOR_SWITCH_INTERVAL = 10

async def shutdown_client_tasks():
    print("\n🔵 Shutting down client tasks gracefully...")
    tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    print("🔵 All client tasks cancelled.")

async def send_audio_and_detection(uri):
    audio_queue = th_queue.Queue(maxsize=100)
    stop_event = Event()
    detector_manager = DetectorManager(switch_interval=DETECTOR_SWITCH_INTERVAL)
    detection_thread = None 

    def detection_reader_thread_func(loop, websocket_ref, stop_event_ref, manager_ref):
        print("Detection reader thread started")
        while not stop_event_ref.is_set():
            detection_message = manager_ref.get_latest_detection()
            if detection_message:
                if websocket_ref is None: # Should not happen if thread started after connection
                    if stop_event_ref.is_set(): break
                    print("Detection reader: websocket_ref is None, cannot send.", file=sys.stderr)
                    time.sleep(0.1) # Wait before checking again
                    continue

                try:
                    # The primary check will be the exception handling during the send itself.
                    # We assume if the websocket_ref object exists and the loop is running,
                    # we can attempt the send.
                    # print(f"Debug: Attempting to send: {detection_message} via {type(websocket_ref)}") # Debug
                    
                    future = asyncio.run_coroutine_threadsafe(
                        websocket_ref.send(detection_message), loop
                    )
                    future.result(timeout=2.0) # Wait for send completion with a 2-second timeout

                except websockets.exceptions.ConnectionClosed:
                    print(f"Detection reader thread: ConnectionClosed while trying to send '{detection_message}'. Signalling stop.", file=sys.stderr)
                    stop_event_ref.set() # Signal other parts of the client to stop
                    break # Exit the thread's loop
                except asyncio.TimeoutError:
                    print(f"Detection reader thread: Timeout sending message '{detection_message}'. Connection might be stalled.", file=sys.stderr)
                    # Optionally, you could implement a retry mechanism or signal a problem.
                    # For now, it will just try again with the next message.
                except RuntimeError as rte: 
                    if "cannot schedule new futures after shutdown" in str(rte).lower() or \
                       "event loop is closed" in str(rte).lower():
                        print(f"Detection reader thread: Event loop shutting down ({rte}). Exiting.", file=sys.stderr)
                        stop_event_ref.set()
                        break
                    else:
                         print(f"Detection reader thread: Unhandled Runtime error: {rte}", file=sys.stderr)
                         stop_event_ref.set() # Likely a critical issue
                         break
                except Exception as e: 
                    # Catch any other unexpected errors during the send attempt
                    print(f"Detection reader thread: Unexpected error sending '{detection_message}': {type(e).__name__}: {e}", file=sys.stderr)
                    # Depending on the error, you might want to set stop_event_ref.set()
                    # For now, log and continue, but if this happens frequently, investigate 'e'.
            
            time.sleep(0.05) # Interval for checking the manager's queue
            
        print("Detection reader thread exiting")

    try:
        # print(f"DEBUG: Attempting to connect to {uri} using websockets version: {websockets.__version__}")
        async with websockets.connect(uri) as websocket: # websocket here should be WebSocketClientProtocol
            # print(f"DEBUG: Connected. websocket object type: {type(websocket)}")
            print(f"🔵 Attempting to connect to {uri} as {DEVICE_TYPE}")
            await websocket.send(DEVICE_TYPE)
            print(f"🔵 Connected to {uri} as {DEVICE_TYPE}")
            print("🎤 Recording... Press Ctrl+C to stop and exit.")

            detector_manager.start()
            loop = asyncio.get_event_loop()
            
            detection_thread = threading.Thread(
                target=detection_reader_thread_func,
                args=(loop, websocket, stop_event, detector_manager),
                daemon=True
            )
            detection_thread.start()
            print("Detection reader thread initiated")

            def audio_callback(indata, frames, time_info, status):
                if status: print(f"Sounddevice warning: {status}", file=sys.stderr)
                if not stop_event.is_set():
                    try: audio_queue.put_nowait(indata.copy().tobytes())
                    except th_queue.Full: pass

            with sd.InputStream(
                samplerate=config.CLIENT_TARGET_SAMPLE_RATE,
                channels=1,
                blocksize=CHUNK_SIZE,
                callback=audio_callback,
                dtype='float32'
            ) as stream:
                print("Audio stream started.")
                try:
                    while not stop_event.is_set():
                        try:
                            for _ in range(audio_queue.qsize()):
                                data_chunk = audio_queue.get_nowait()
                                await websocket.send(data_chunk)
                        except th_queue.Empty: pass
                        except websockets.exceptions.ConnectionClosed:
                            print("🔴 Connection to server lost during audio send."); stop_event.set(); raise
                        except Exception as e:
                            print(f"Error sending audio chunk: {e}", file=sys.stderr); stop_event.set(); raise

                        try:
                            server_message = await asyncio.wait_for(websocket.recv(), timeout=0.01)
                            if isinstance(server_message, str): print(f"📝 SERVER: {server_message.strip()}")
                        except asyncio.TimeoutError: await asyncio.sleep(0.005); continue
                        except websockets.exceptions.ConnectionClosed:
                            print("🔴 Connection to server lost during message receive."); stop_event.set(); break 
                        except Exception as e:
                            print(f"Error receiving message from server: {e}", file=sys.stderr); stop_event.set(); break
                except websockets.exceptions.ConnectionClosed: print("🔴 Main loop: Connection to server lost.")
                except asyncio.CancelledError: print("\nClient send_audio_and_detection task cancelled."); stop_event.set(); raise
                except Exception as e: print(f"Unexpected error in main async loop: {e}", file=sys.stderr); stop_event.set()
                finally: stop_event.set(); print("🎤 Audio stream processing stopped.")
    except ConnectionRefusedError: print(f"❌ Connection refused at {uri}.", file=sys.stderr)
    except websockets.exceptions.InvalidURI: print(f"❌ Invalid WebSocket URI: {uri}", file=sys.stderr)
    except websockets.exceptions.WebSocketException as e: print(f"❌ WebSocket error: {e}", file=sys.stderr)
    except OSError as e: print(f"❌ OS error: {e}", file=sys.stderr)
    except asyncio.CancelledError: print("Client send_audio_and_detection function caught CancelledError.")
    except Exception as e:
        if not isinstance(e, (asyncio.CancelledError, KeyboardInterrupt)):
            print(f"❌ Unexpected error during client execution: {e}", file=sys.stderr)
    finally:
        print("🔵 send_audio_and_detection function finishing...")
        stop_event.set()
        if detection_thread and detection_thread.is_alive():
            print("Waiting for detection reader thread to join...")
            detection_thread.join(timeout=2.0)
            if detection_thread.is_alive(): print("Warning: Detection reader thread did not join cleanly.", file=sys.stderr)
        print("🔵 Stopping detector manager...")
        if detector_manager: detector_manager.stop()
        print("🔵 Detector manager stopped.")

if __name__ == "__main__":
    server_ip = "192.168.1.22" 
    # If you have config.SERVER_HOST and config.AUDIO_SERVER_PORT defined for the server
    # and the client is on the same machine or can resolve that host:
    # server_uri = f"ws://{config.SERVER_HOST}:{config.AUDIO_SERVER_PORT}"
    # Otherwise, use the actual IP.
    try:
        server_uri = f"ws://{sys.argv[1]}:{config.AUDIO_SERVER_PORT}" if len(sys.argv) > 1 else f"ws://{server_ip}:{config.AUDIO_SERVER_PORT}"
    except NameError: # In case config is not fully imported here.
        server_uri = f"ws://{server_ip}:8765"

    print(f"Connecting to server at {server_uri}")
    main_loop = asyncio.get_event_loop()
    try:
        main_loop.run_until_complete(send_audio_and_detection(server_uri))
    except KeyboardInterrupt: print("\n🔴 User initiated shutdown (Ctrl+C).")
    except Exception as e:
         if not isinstance(e, asyncio.CancelledError): print(f"❌ Error during client main execution: {e}", file=sys.stderr)
    finally:
        print("🔵 Initiating client shutdown sequence...")
        if main_loop.is_running(): main_loop.run_until_complete(shutdown_client_tasks())
        else: asyncio.run(shutdown_client_tasks())
        if not main_loop.is_closed(): main_loop.close(); print("🔵 Asyncio loop closed.")
        print("🔵 Client script finished.")
        sys.exit(0)