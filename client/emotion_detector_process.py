# emotion_detector_process.py
from emotion_detector import EmotionDetector
import multiprocessing as mp
import time

def emotion_detector_worker(emotion_output_q):
    """
    Worker function that runs the emotion detector and sends results to the output queue
    
    Args:
        emotion_output_q: Queue to which detected emotions are sent
    """
    print("Starting emotion detector worker process...")
    
    # Initialize the emotion detector
    detector = EmotionDetector()
    detector.start_emotion_detection()
    
    last_emotion = None
    
    try:
        print("Emotion detection active and running...")
        while True:  # Keep running until terminated
            latest_emotion = detector.get_latest_emotion()
            
            if latest_emotion:
                # Only send if emotion changed
                if latest_emotion != last_emotion:
                    print(f"Emotion detector: Detected {latest_emotion}")
                    emotion_output_q.put(latest_emotion)
                    last_emotion = latest_emotion
            
            # Prevent high CPU usage
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("Emotion detector received keyboard interrupt")
    except Exception as e:
        print(f"Error in emotion detector: {e}")
    finally:
        print("Stopping emotion detector...")
        detector.stop()
        print("Emotion detector stopped")
