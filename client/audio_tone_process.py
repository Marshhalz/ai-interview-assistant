import time
import numpy as np
import sounddevice as sd
from collections import deque
from audio_tone_detector import AudioToneDetector

SAMPLE_RATE = 16000  # Required rate for the emotion model
BUFFER_SECONDS = 3   # Buffer size for emotion analysis
TONE_INTERVAL = 2.0  # How often to detect tone (seconds)

def audio_tone_worker(tone_output_q):
    """
    Worker function to detect audio tone in a separate process.
    
    Args:
        tone_output_q: A multiprocessing.Queue to send detected tones
    """
    print("Starting audio tone detector worker process...")
    
    # Initialize the audio buffer
    buffer_size = SAMPLE_RATE * BUFFER_SECONDS
    audio_buffer = deque(maxlen=buffer_size)
    
    # Load the audio tone detection model
    try:
        detector = AudioToneDetector(local_dir="./wav2vec2_emotion_model")
        print("Audio tone detection model loaded successfully")
    except Exception as e:
        print(f"Error loading audio tone detection model: {e}")
        # Try loading from the model name if local directory fails
        try:
            detector = AudioToneDetector()
            print("Audio tone detection model loaded from HuggingFace")
        except Exception as e:
            print(f"Failed to load audio tone detection model: {e}")
            return
    
    last_tone = None
    last_detection_time = time.time()
    
    # Keep track of recent tones for smoothing
    tone_history = []
    tone_history_max = 3
    
    def audio_callback(indata, frames, time_info, status):
        """Callback to collect audio data"""
        if status:
            print(f"Audio callback status: {status}")
        # Add the audio data to our buffer
        audio_buffer.extend(indata[:, 0])  # Assume mono audio
    
    # Start recording audio
    try:
        with sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            callback=audio_callback,
            blocksize=int(SAMPLE_RATE * 0.5),  # Process in 500ms blocks
            dtype='float32'
        ):
            print("Audio tone detector stream started")
            
            while True:
                current_time = time.time()
                
                # Only process tones at the specified interval
                if current_time - last_detection_time >= TONE_INTERVAL and len(audio_buffer) >= SAMPLE_RATE:
                    # Convert buffer to numpy array for processing
                    audio_data = np.array(list(audio_buffer), dtype=np.float32)
                    
                    try:
                        # Detect tone
                        tone = detector.process_audio_chunk(audio_data, SAMPLE_RATE)
                        
                        # Add to history for smoothing
                        tone_history.append(tone)
                        if len(tone_history) > tone_history_max:
                            tone_history.pop(0)
                        
                        # Simple majority vote for smoothing
                        if tone_history:
                            from collections import Counter
                            tone = Counter(tone_history).most_common(1)[0][0]
                        
                        # Only send if tone changed
                        if tone != last_tone:
                            print(f"Detected audio tone: {tone}")
                            tone_output_q.put(tone)
                            last_tone = tone
                        
                    except Exception as e:
                        print(f"Error detecting audio tone: {e}")
                    
                    last_detection_time = current_time
                
                # Sleep a bit to prevent high CPU usage
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("Audio tone detector interrupted")
    except Exception as e:
        print(f"Error in audio tone detector: {e}")
    finally:
        print("Audio tone detector worker process ending")
