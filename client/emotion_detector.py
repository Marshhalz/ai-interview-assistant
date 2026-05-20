from transformers import AutoImageProcessor, AutoModelForImageClassification
import cv2
import numpy as np
import torch
from PIL import Image
from collections import Counter
import time
import threading
import queue

class EmotionDetector:
    def __init__(self):
        self.processor = AutoImageProcessor.from_pretrained("dima806/facial_emotions_image_detection")
        self.model = AutoModelForImageClassification.from_pretrained("dima806/facial_emotions_image_detection")
        self.emotion_history = []
        self.max_history = 5
        self.last_detection_time = 0
        self.detection_interval = 0.3
        self.emotion_queue = queue.Queue()
        self.running = True
        self.current_emotion = "Unknown"

    def detect_emotion(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        predicted_class_idx = outputs.logits.argmax(-1).item()
        confidence = torch.nn.functional.softmax(outputs.logits, dim=-1)[0, predicted_class_idx].item()
        emotion = self.model.config.id2label[predicted_class_idx]
        return emotion, confidence

    def start_emotion_detection(self):
        self.cap = cv2.VideoCapture(0)
        self.detection_thread = threading.Thread(target=self._emotion_detection_loop)
        self.detection_thread.start()

    def _emotion_detection_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            current_time = time.time()
            if current_time - self.last_detection_time >= self.detection_interval:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                emotion, confidence = self.detect_emotion(frame_pil)
                self.emotion_history.append(emotion)
                if len(self.emotion_history) > self.max_history:
                    self.emotion_history = self.emotion_history[-self.max_history:]
                
                if self.emotion_history:
                    most_common_emotion = Counter(self.emotion_history).most_common(1)[0][0]
                    if most_common_emotion != self.current_emotion:
                        self.current_emotion = most_common_emotion
                        self.emotion_queue.put(most_common_emotion)
                
                self.last_detection_time = current_time

            time.sleep(0.01)  # Prevent high CPU usage

    def get_latest_emotion(self):
        emotions = []
        while not self.emotion_queue.empty():
            emotions.append(self.emotion_queue.get())
        return emotions[-1] if emotions else None

    def stop(self):
        self.running = False
        if hasattr(self, 'detection_thread'):
            self.detection_thread.join()
        if hasattr(self, 'cap'):
            self.cap.release()
