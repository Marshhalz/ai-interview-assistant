import time
import threading
import multiprocessing as mp
from enum import Enum
import queue as th_queue # Use standard queue for thread safety
import sys # Import sys for stderr

# Import the detector worker functions (these run in separate processes)
from emotion_detector_process import emotion_detector_worker
from audio_tone_process import audio_tone_worker

# Define Enum for detector types
class DetectorType(Enum):
    EMOTION = "emotion"
    AUDIO_TONE = "audio_tone"

class DetectorManager:
    """
    Manages the emotion and audio tone detector processes and consolidates their output.
    """
    def __init__(self, switch_interval=10):
        """
        Initialize the detector manager.
        
        Args:
            switch_interval: Time in seconds for the *old* switching logic (now unused).
                           Kept for potential future use or if the workers themselves
                           need this interval for their internal logic.
        """
        self.switch_interval = switch_interval # This interval is currently NOT used for switching output
        
        # --- Queues for communication ---
        # Output queues from worker processes to the manager thread
        self.emotion_queue = mp.Queue() # Worker process -> Manager thread
        self.audio_tone_queue = mp.Queue() # Worker process -> Manager thread
        # Output queue from the manager thread to the client's asyncio loop thread
        # Using a standard queue here as it's within the same process but accessed by different threads
        self.output_queue_to_client = th_queue.Queue() # Manager thread -> Client send thread

        # --- Detector Processes ---
        self.emotion_process = mp.Process(
            target=emotion_detector_worker,
            # Pass the queue where the emotion worker should put its results
            args=(self.emotion_queue,),
            daemon=True # Daemon processes are killed automatically when the main process exits
        )
        
        self.audio_tone_process = mp.Process(
            target=audio_tone_worker,
            # Pass the queue where the audio tone worker should put its results
            args=(self.audio_tone_queue,),
            daemon=True
        )
        
        self.running = False
        self.manager_thread = None # Thread to read from worker queues and consolidate

    def start(self):
        """Start the detector manager thread and all detector processes."""
        if self.running:
            print("DetectorManager is already running.")
            return
        
        print("Starting emotion and audio tone detector processes...")
        
        # Start both detection processes
        try:
            self.emotion_process.start()
            print(f"Emotion process started with PID: {self.emotion_process.pid}")
        except Exception as e:
            print(f"Failed to start emotion process: {e}", file=sys.stderr)

        try:
            self.audio_tone_process.start()
            print(f"Audio tone process started with PID: {self.audio_tone_process.pid}")
        except Exception as e:
            print(f"Failed to start audio tone process: {e}", file=sys.stderr)
        
        self.running = True
        # Start the manager thread to read from the worker queues
        self.manager_thread = threading.Thread(target=self._manager_loop, daemon=True)
        self.manager_thread.start()
        print("Detector manager thread started.")
        
    def _manager_loop(self):
        """
        Main loop that reads results from both detector queues and forwards them.
        Runs in a separate thread within the client process.
        """
        print("Detector manager loop thread started.")
        
        # Use poll() or non-blocking get with timeout on multiprocessing queues
        # to read from both without blocking
        QUEUE_READ_TIMEOUT = 0.05 # Small timeout to check queues frequently

        while self.running:
            # --- Read from Emotion Queue ---
            try:
                # Get items from the emotion queue without blocking
                # Use a loop to get all available items currently in the queue
                while True:
                    emotion_data = self.emotion_queue.get(block=False) # Non-blocking read
                    # Format the output - Add a tag so the client's sender knows what it is
                    # The payload from the worker is expected to be the emotion label string
                    formatted_output = f"EMOTION:{emotion_data}"
                    # Put the formatted output onto the queue for the client sender thread
                    self.output_queue_to_client.put(formatted_output)
                    # print(f"Manager forwarded emotion: {emotion_data}") # Debugging
            except (th_queue.Empty, mp.queues.Empty):
                # print("Emotion queue empty.") # Debugging empty queue
                pass # Expected when the queue is empty
            except Exception as e:
                print(f"Manager thread error reading from emotion queue: {e}", file=sys.stderr)


            # --- Read from Audio Tone Queue ---
            try:
                # Get items from the audio tone queue without blocking
                 while True:
                    tone_data = self.audio_tone_queue.get(block=False) # Non-blocking read
                    # Format the output - Add a tag
                    # The payload from the worker is expected to be the tone string (e.g., "audio_neutral")
                    formatted_output = f"TONE:{tone_data}"
                    # Put the formatted output onto the queue for the client sender thread
                    self.output_queue_to_client.put(formatted_output)
                    # print(f"Manager forwarded audio tone: {tone_data}") # Debugging
            except (th_queue.Empty, mp.queues.Empty):
                # print("Audio tone queue empty.") # Debugging empty queue
                pass # Expected when the queue is empty
            except Exception as e:
                 print(f"Manager thread error reading from audio tone queue: {e}", file=sys.stderr)

            # Sleep briefly to prevent the loop from consuming 100% CPU
            # This sleep is separate from the queue.get timeout, ensures the loop doesn't spin too fast
            # if both queues are constantly empty.
            time.sleep(0.01) # Sleep for 10ms


        print("Detector manager loop thread exiting.")
        # Clean up queues on shutdown? multiprocessing Queues might need joining/closing

    def get_latest_detection(self):
        """
        Get the latest detection result (non-blocking) from the consolidated queue.
        Called by the client's WebSocket sending thread.
        
        Returns:
            str: The latest detection result (e.g., "EMOTION:happy" or "TONE:audio_neutral"),
                 or None if no new results.
        """
        try:
            # Get one item from the consolidated queue for the client sender
            result = self.output_queue_to_client.get(block=False) # Non-blocking read
            # print(f"Getting detection from manager output queue: {result}") # Debugging getting for send
            return result
        except th_queue.Empty:
            return None # No new results available
        except Exception as e:
            print(f"Error getting detection from manager output queue: {e}", file=sys.stderr)
            return None

    def stop(self):
        """Stop all detector processes and the manager thread."""
        print("Stopping DetectorManager...")
        self.running = False # Signal the manager loop to stop

        # Give the manager loop a moment to see the running=False flag
        if self.manager_thread and self.manager_thread.is_alive():
            # It's hard to forcefully stop a thread. Rely on the loop condition.
            self.manager_thread.join(timeout=1.0) # Wait briefly for thread to finish
            if self.manager_thread.is_alive():
                print("Manager thread did not stop gracefully.", file=sys.stderr)
        
        # Terminate the worker processes (cleaner than relying on daemon exit during complex shutdown)
        print("Terminating detector worker processes...")
        if self.emotion_process and self.emotion_process.is_alive():
            try:
                self.emotion_process.terminate()
                self.emotion_process.join(timeout=1.0) # Wait briefly
                print(f"Emotion process {self.emotion_process.pid} stopped.")
            except Exception as e:
                 print(f"Error terminating emotion process: {e}", file=sys.stderr)

        if self.audio_tone_process and self.audio_tone_process.is_alive():
            try:
                self.audio_tone_process.terminate()
                self.audio_tone_process.join(timeout=1.0) # Wait briefly
                print(f"Audio tone process {self.audio_tone_process.pid} stopped.")
            except Exception as e:
                 print(f"Error terminating audio tone process: {e}", file=sys.stderr)

        # Close multiprocessing queues (best practice after joining processes)
        print("Closing DetectorManager queues...")
        try:
            self.emotion_queue.close()
            self.audio_tone_queue.close()
            # self.output_queue_to_client is a standard queue, doesn't have close()
            # if it were mp.Queue, we'd close it here.
            # print("Standard queue does not need explicit close().")
        except Exception as e:
             print(f"Error closing detector manager queues: {e}", file=sys.stderr)

        print("DetectorManager stopped.")