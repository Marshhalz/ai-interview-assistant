import os
import torch
import numpy as np
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

class AudioToneDetector:
    """
    A class to detect emotional tone from audio using a pretrained Wav2Vec2 model.
    This model can classify audio into emotional categories.
    """
    
    def __init__(self, model_name=None, local_dir=None):
        """
        Initialize the AudioToneDetector with either a model name or a local directory.
        """
        print("Initializing AudioToneDetector...")
        local_dir = local_dir or "./wav2vec2_emotion_model"
        model_name = model_name or "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
        
        try:
            # Try to load from local directory first
            if os.path.exists(local_dir):
                print(f"Loading model from local directory: {local_dir}")
                self.processor = Wav2Vec2Processor.from_pretrained(local_dir)
                self.model = Wav2Vec2ForSequenceClassification.from_pretrained(local_dir)
            else:
                print(f"Local directory not found. Loading model from {model_name}...")
                self.processor = Wav2Vec2Processor.from_pretrained(model_name)
                self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
                
                # Save model locally for faster loading in future
                print(f"Saving model to {local_dir}")
                self.processor.save_pretrained(local_dir)
                self.model.save_pretrained(local_dir)
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Map the output indices to emotion labels based on the model
            # This model has 3 classes: neutral, positive, negative
            self.id2emotion = {
                0: "neutral", 
                1: "positive", 
                2: "negative"
            }
            
            print("AudioToneDetector initialized successfully")
        except Exception as e:
            print(f"Error loading audio tone model: {e}")
            self.processor = None
            self.model = None
    
    def detect_tone(self, audio_data, sampling_rate=16000):
        """
        Detect emotional tone from audio data.
        
        Args:
            audio_data (np.array): Audio data as a numpy array
            sampling_rate (int): Sampling rate of the audio data
            
        Returns:
            str: Detected emotional tone
            float: Confidence score
        """
        if self.model is None:
            return "unknown", 0.0
        
        try:
            # Resample if necessary - this is important as the model expects 16kHz
            if sampling_rate != 16000:
                print(f"Warning: Model expects 16kHz audio, but got {sampling_rate}Hz")
                # You may add resampling logic here if needed
            
            # Process the audio data
            with torch.no_grad():
                inputs = self.processor(audio_data, sampling_rate=16000, return_tensors="pt", padding=True)
                outputs = self.model(**inputs)
                
            # Get the predicted class and confidence
            predicted_class_id = outputs.logits.argmax(-1).item()
            confidence = torch.softmax(outputs.logits, dim=-1)[0, predicted_class_id].item()
            predicted_tone = self.id2emotion.get(predicted_class_id, "unknown")
            
            return predicted_tone, confidence
            
        except Exception as e:
            print(f"Error during audio tone detection: {e}")
            return "unknown", 0.0
        
    def process_audio_chunk(self, chunk, sampling_rate=16000):
        """
        Process an audio chunk and return the detected tone.
        This is a convenience method for real-time processing.
        
        Args:
            chunk (np.array): Audio chunk as a numpy array
            sampling_rate (int): Sampling rate of the audio data
            
        Returns:
            str: Detected emotional tone
        """
        tone, confidence = self.detect_tone(chunk, sampling_rate)
        return f"audio_{tone}" # Prefixed to distinguish from visual emotions
