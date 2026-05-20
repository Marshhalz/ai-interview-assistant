import numpy as np
import time
from collections import deque
import os
import sys
import logging

# Keep these if needed by your CPU libraries, though can be set globally if preferred
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

# Import configuration
import config

# --- Setup Logging ---
logger = logging.getLogger(__name__)

class CPUAudioTranscriber:
    def __init__(self):
        logger.info("Initializing CPUAudioTranscriber...")
        try:
            self.model = WhisperModel(
                config.WHISPER_MODEL_SIZE,
                device="cpu",
                compute_type=config.CPU_COMPUTE_TYPE,
                download_root=config.WHISPER_MODELS_DIR
            )
            logger.info(f"Faster Whisper model ({config.WHISPER_MODEL_SIZE}) loaded on CPU.")
        except Exception as e:
            logger.error(f"Error loading Faster Whisper model on CPU: {e}", exc_info=True)
            self.model = None

        self._vad_buffer = deque(maxlen=config.CPU_SAMPLE_RATE * config.VAD_BUFFER_SECONDS)
        self._current_segment = []
        self._speech_active = False
        self._last_speech_time_abs = time.time()
        self._last_vad_process_time_abs = time.time()

    def process_audio_chunk(self, audio_chunk: np.ndarray):
        if self.model is None:
            logger.error("CPU worker: Model not loaded, cannot process audio.")
            return "[Error: CPU model not loaded]"
        if not isinstance(audio_chunk, np.ndarray) or audio_chunk.dtype != np.float32:
            audio_chunk = np.array(audio_chunk, dtype=np.float32)

        self._vad_buffer.extend(audio_chunk)
        current_time_abs = time.time()
        processed_transcript = None

        min_vad_process_len = int(config.CPU_SAMPLE_RATE * 0.5)
        time_since_last_vad = current_time_abs - self._last_vad_process_time_abs
        vad_process_needed = (len(self._vad_buffer) >= min_vad_process_len or \
                              time_since_last_vad > (config.VAD_BUFFER_SECONDS * 0.8)) and \
                             len(self._vad_buffer) > 0

        if vad_process_needed:
            audio_array_for_vad = np.array(list(self._vad_buffer), dtype=np.float32)
            norm_factor = np.max(np.abs(audio_array_for_vad))
            audio_array_normalized = audio_array_for_vad / norm_factor if norm_factor > 0 else audio_array_for_vad

            vad_options = VadOptions(
                threshold=config.VAD_THRESHOLD,
                min_speech_duration_ms=int(config.MIN_SPEECH_DURATION_FOR_TRANSCRIPTION * 1000 * 0.8),
                min_silence_duration_ms=config.MIN_SILENCE_MS,
                speech_pad_ms=config.VAD_SPEECH_PAD_MS
            )
            try:
                speech_chunks_in_buffer = get_speech_timestamps(
                    audio_array_normalized,
                    vad_options=vad_options,
                    sampling_rate=config.CPU_SAMPLE_RATE
                )
            except Exception as e:
                logger.error(f"CPU worker VAD error: {e}", exc_info=True)
                speech_chunks_in_buffer = []
            self._last_vad_process_time_abs = current_time_abs
            detected_speech_now = len(speech_chunks_in_buffer) > 0

            if detected_speech_now:
                self._current_segment.extend(audio_array_for_vad)
                self._vad_buffer.clear()
                self._last_speech_time_abs = current_time_abs
                self._speech_active = True
            elif self._speech_active:
                silence_duration_ms = (current_time_abs - self._last_speech_time_abs) * 1000
                if silence_duration_ms > config.MIN_SILENCE_MS:
                    if self._current_segment:
                        logger.debug(f"CPU worker: Silence detected ({silence_duration_ms:.2f}ms), processing segment ({len(self._current_segment)/config.CPU_SAMPLE_RATE:.2f}s)...")
                        segment_audio_array = np.array(self._current_segment, dtype=np.float32)
                        processed_transcript = self.transcribe_segment(segment_audio_array)
                        self._current_segment = []
                    self._speech_active = False
                    self._vad_buffer.clear()
                else:
                    self._current_segment.extend(audio_array_for_vad)
                    self._vad_buffer.clear()
            else: # No speech detected, not active
                 if len(self._vad_buffer) > config.CPU_SAMPLE_RATE * config.VAD_BUFFER_SECONDS * 0.9 : # Clear if buffer is nearly full during silence
                     self._vad_buffer.clear()


        if len(self._current_segment) > config.CPU_SAMPLE_RATE * config.SEGMENT_BUFFER_SECONDS_MAX:
            if not processed_transcript:
                logger.debug(f"CPU worker: Segment reached max length ({config.SEGMENT_BUFFER_SECONDS_MAX}s), forcing process...")
                segment_audio_array = np.array(self._current_segment, dtype=np.float32)
                processed_transcript = self.transcribe_segment(segment_audio_array)
                self._current_segment = []
                self._speech_active = False
                self._vad_buffer.clear()
        return processed_transcript

    def transcribe_segment(self, audio_data: np.ndarray):
        if self.model is None: return "[Error: CPU model not loaded]"
        if not isinstance(audio_data, np.ndarray) or audio_data.dtype != np.float32:
            audio_data = np.array(audio_data, dtype=np.float32)

        pad_samples = int(config.CPU_SAMPLE_RATE * 0.2)
        actual_pad = min(pad_samples, len(audio_data) // 2 - 1) if len(audio_data) > 2 else 0
        actual_pad = max(0, actual_pad) # ensure non-negative
        segment_audio_padded = np.pad(audio_data, (actual_pad, actual_pad), mode='constant') if actual_pad > 0 else audio_data

        if len(segment_audio_padded) < config.CPU_SAMPLE_RATE * config.MIN_SPEECH_DURATION_FOR_TRANSCRIPTION:
            return "[Speech too short]"
        try:
            segments, info = self.model.transcribe(
                segment_audio_padded, language="en", vad_filter=False, beam_size=3, best_of=3
            )
            transcript_text = " ".join([seg.text for seg in segments]).strip()
            logger.debug(f"CPU worker: Transcribed '{transcript_text}'")
            return transcript_text or "[No speech detected]"
        except Exception as e:
            logger.error(f"CPU worker Transcription error: {e}", exc_info=True)
            return "[Transcription Error]"

    def finalize(self):
        logger.info("CPU worker: Finalizing audio segment...")
        final_transcript = None
        remaining_audio = list(self._current_segment) + list(self._vad_buffer)
        if remaining_audio:
            logger.debug(f"CPU worker: Finalizing remaining audio ({len(remaining_audio)/config.CPU_SAMPLE_RATE:.2f}s)...")
            segment_audio_array = np.array(remaining_audio, dtype=np.float32)
            final_transcript = self.transcribe_segment(segment_audio_array)
        self._current_segment = []
        self._vad_buffer.clear()
        self._speech_active = False
        self._last_speech_time_abs = time.time()
        self._last_vad_process_time_abs = time.time()
        return final_transcript

def cpu_worker(audio_input_queue, transcription_output_queue):
    if not logging.getLogger().hasHandlers(): # Configure logging if not done by parent
        logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
    logger.info("CPU worker process started.")
    transcribers = {}
    while True:
        try:
            item = audio_input_queue.get()
            if item is None:
                logger.info("CPU worker received shutdown signal.")
                break
            if isinstance(item, tuple) and len(item) == 2:
                message_type, payload = item
                if message_type == "audio":
                    device_type, audio_chunk = payload
                    if device_type not in transcribers:
                        logger.info(f"CPU worker creating transcriber for {device_type}")
                        transcribers[device_type] = CPUAudioTranscriber()
                    transcript = transcribers[device_type].process_audio_chunk(audio_chunk)
                    if transcript:
                        transcription_output_queue.put(("transcript", (device_type, transcript)))
                elif message_type == "finalize":
                    device_type = payload
                    logger.info(f"CPU worker received finalize signal for {device_type}.")
                    if device_type in transcribers:
                        final_transcript = transcribers[device_type].finalize()
                        if final_transcript:
                            transcription_output_queue.put(("transcript", (device_type, final_transcript)))
                        # del transcribers[device_type] # Optional: remove transcriber
                    else:
                        logger.warning(f"CPU worker: Finalize called for unknown device type {device_type}")
                else:
                    logger.warning(f"CPU worker received unknown message type: {message_type}")
            else:
                logger.error(f"CPU worker received malformed item: {item}")
        except KeyboardInterrupt:
            logger.info("CPU worker received KeyboardInterrupt.")
            break
        except Exception as e:
            logger.error(f"CPU worker general error: {e}", exc_info=True)
            # transcription_output_queue.put(("server_message", f"CPU Worker Error: {e}")) # Potentially noisy

    logger.info("CPU worker performing final finalization on shutdown...")
    for device_type, transcriber in list(transcribers.items()):
        try:
            final_transcript = transcriber.finalize()
            if final_transcript:
                transcription_output_queue.put(("transcript", (device_type, final_transcript)))
        except Exception as e:
            logger.error(f"Error during CPU worker finalization for {device_type}: {e}", exc_info=True)
    logger.info("CPU worker process finished.")