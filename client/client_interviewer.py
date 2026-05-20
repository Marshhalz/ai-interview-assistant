# client_interviewer.py
import asyncio
import websockets
import sounddevice as sd
import numpy as np
import sys
import queue as th_queue # Renamed to avoid conflict with multiprocessing.Queue if used
from threading import Event

# Import configuration for sample rate, though server URI is still hardcoded here for simplicity
# If you build a client config loader, you could get SERVER_URI from there too.
import config 

# SAMPLE_RATE = 24000 # Now from config
CHUNK_SIZE = 1024 # This can remain a client-specific detail or moved to config if desired
DEVICE_TYPE = "Interviewer"

async def shutdown_client_tasks(): # Renamed to be more specific
    print("\n🔵 Shutting down client tasks gracefully...")
    tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    print("🔵 All client tasks cancelled.")


async def send_audio(uri):
    audio_queue = th_queue.Queue(maxsize=100) # Maxsize to prevent unbounded growth if network is slow
    stop_event = Event()

    try:
        async with websockets.connect(uri) as websocket:
            print(f"🔵 Attempting to connect to {uri} as {DEVICE_TYPE}")
            await websocket.send(DEVICE_TYPE)
            print(f"🔵 Connected to {uri} as {DEVICE_TYPE}")
            print("🎤 Recording... Press Ctrl+C to stop and exit.")

            def callback(indata, frames, time_info, status):
                if status:
                    print(f"Sounddevice warning: {status}", file=sys.stderr)
                if not stop_event.is_set():
                    try:
                        audio_queue.put_nowait(indata.copy().tobytes())
                    except th_queue.Full:
                        # print("Client audio queue full, dropping data.", file=sys.stderr) # Can be noisy
                        pass

            with sd.InputStream(
                samplerate=config.CLIENT_TARGET_SAMPLE_RATE, # Use from config
                channels=1,
                blocksize=CHUNK_SIZE,
                callback=callback,
                dtype='float32'
            ) as stream:
                try:
                    while True:
                        # Send audio data
                        try:
                            # Send multiple chunks if available to clear queue faster
                            for _ in range(audio_queue.qsize()): # Iterate over current size
                                data_chunk = audio_queue.get_nowait()
                                await websocket.send(data_chunk)
                        except th_queue.Empty:
                            pass # Expected
                        except websockets.exceptions.ConnectionClosed:
                            print("🔴 Connection to server lost during audio send.")
                            raise
                        except Exception as e:
                            print(f"Error sending audio chunk: {e}", file=sys.stderr)
                            raise

                        # Receive messages
                        try:
                            server_message = await asyncio.wait_for(websocket.recv(), timeout=0.01) # Short timeout
                            if isinstance(server_message, str):
                                print(f"📝 SERVER: {server_message.strip()}")
                            # else:
                            #     print(f"Received non-string message: {type(server_message)}")
                        except asyncio.TimeoutError:
                            await asyncio.sleep(0.005) # Yield if no message
                            continue
                        except websockets.exceptions.ConnectionClosed:
                            print("🔴 Connection to server lost during message receive.")
                            break
                        except Exception as e:
                            print(f"Error receiving message from server: {e}", file=sys.stderr)
                            break
                except websockets.exceptions.ConnectionClosed:
                    print("🔴 Connection to server lost.")
                except asyncio.CancelledError:
                    print("\nClient send_audio task cancelled.")
                    raise 
                except Exception as e:
                    print(f"An unexpected error occurred in send_audio loop: {e}", file=sys.stderr)
                finally:
                    stop_event.set()
                    print("🎤 Recording stopped.")
    except ConnectionRefusedError:
        print(f"❌ Connection refused. Is the server running at {uri}?")
    except websockets.exceptions.InvalidURI:
        print(f"❌ Invalid WebSocket URI: {uri}")
    except websockets.exceptions.WebSocketException as e:
        print(f"❌ WebSocket error: {e}")
    except OSError as e:
        print(f"❌ OS error (e.g. audio device issue): {e}")
        print("Please check your audio device settings.")
    except asyncio.CancelledError:
        print("Client send_audio function caught CancelledError.")
    except Exception as e:
        if not isinstance(e, (asyncio.CancelledError, KeyboardInterrupt)):
            print(f"❌ An unexpected error occurred during client execution: {e}", file=sys.stderr)
    finally:
        stop_event.set()
        print("send_audio function finished.")


if __name__ == "__main__":
    # It's better to get this from an argument or a simple config file for the client
    server_ip = "192.168.8.171" # Default to localhost, CHANGE THIS
    server_uri = f"ws://{server_ip}:{config.AUDIO_SERVER_PORT}" # Use port from config
    
    print(f"Connecting to server at {server_uri}")
    main_loop = asyncio.get_event_loop()
    try:
        main_loop.run_until_complete(send_audio(server_uri))
    except KeyboardInterrupt:
        print("\n🔴 User initiated shutdown (Ctrl+C).")
    except Exception as e: # Catch other potential errors from run_until_complete
        if not isinstance(e, asyncio.CancelledError):
             print(f"❌ An error occurred during client main execution: {e}", file=sys.stderr)
    finally:
        print("🔵 Initiating client shutdown sequence...")
        # Ensure all tasks are cancelled, including potentially send_audio itself if it exited early
        if main_loop.is_running():
            main_loop.run_until_complete(shutdown_client_tasks())
        else: # If loop is not running, try to run shutdown tasks in a new temp loop
            asyncio.run(shutdown_client_tasks())

        # Close the loop if it's not already closed
        if not main_loop.is_closed():
            main_loop.close()
            print("🔵 Asyncio loop closed.")
        print("🔵 Client script finished.")
        sys.exit(0)