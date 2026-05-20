# gpu_processor.py
import os
import sys
import time
from collections import deque
import queue
import copy
import logging

from similarity_checker import SimilarityChecker
from question_generation import generate_questions_from_sources, generate_follow_up_questions_from_evaluation
from realtime_evaluation import evaluate_response_with_context
from langchain_ollama import OllamaLLM
import config

logger = logging.getLogger(__name__)

class GPUTextProcessor:
    def __init__(self):
        logger.info("Initializing GPUTextProcessor...")
        self.similarity_checker = None
        self._question_generation_model = None
        self._evaluation_model = None
        self._job_description = None
        self._cv_skills = None
        self._load_models_and_context()

        # Interview session state
        self.interview_active_on_gpu = False # Internal flag for GPU processor
        self.interview_start_time_unix = None
        self.report_data_segments = []

        # --- MODIFIED STATE ---
        # Processing state (to be reset for each interview)
        self._grouped_questions = [] # List of lists, e.g., [["Q1a", "Q1b"], ["Q2"], ...]
        self._interviewee_detections_history = [] # Store as dicts: {"timestamp": unix, "type": str, "label": str}
        self._dialogue_index_at_last_group_update = 0
        self._detection_index_at_last_group_update = 0 # Index into self._interviewee_detections_history
        self._combined_dialogue_for_eval = [] # Store as {"speaker": str, "text": str, "timestamp": unix}
        # REMOVED: _interviewer_questions_for_grouping (redundant)
        # REMOVED: _previous_grouped_questions_for_eval (logic simplified)
        # --- END MODIFIED STATE ---

        self._latest_evaluation_feedback = None
        self._interviewer_suggestion = None
        self._emotion_analysis_enabled = True # Default, can be overridden by server
        
        # New state for dig deeper and question history
        self.evaluations_by_id = {}
        self.topics_to_cover = {}
        self.generated_questions_history = deque(maxlen=3)


    def _load_models_and_context(self):
        try:
            self.similarity_checker = SimilarityChecker(config.SIMILARITY_MODEL_PATH)
            logger.info(f"SimilarityChecker initialized from {config.SIMILARITY_MODEL_PATH}.")
        except Exception as e: logger.error(f"Error loading SimilarityChecker: {e}", exc_info=True)
        try:
            self._question_generation_model = OllamaLLM(model=config.QUESTION_GENERATION_MODEL_NAME)
            logger.info(f"Question Generation Model ({config.QUESTION_GENERATION_MODEL_NAME}) initialized.")
        except Exception as e: logger.error(f"Error initializing QG Model: {e}", exc_info=True)
        try:
            self._evaluation_model = OllamaLLM(model=config.EVALUATION_MODEL_NAME)
            logger.info(f"Evaluation Model ({config.EVALUATION_MODEL_NAME}) initialized.")
        except Exception as e: logger.error(f"Error initializing Eval Model: {e}", exc_info=True)
        try:
            if os.path.exists(config.JOB_DESCRIPTION_PATH):
                with open(config.JOB_DESCRIPTION_PATH, 'r', encoding='utf-8') as f: self._job_description = f.read()
                logger.info(f"Loaded Job Description from {config.JOB_DESCRIPTION_PATH}")
            else: logger.warning(f"Job Description file not found: {config.JOB_DESCRIPTION_PATH}")
        except Exception as e: logger.error(f"Error loading JD: {e}", exc_info=True)
        try:
            if os.path.exists(config.CV_SKILLS_PATH):
                with open(config.CV_SKILLS_PATH, 'r', encoding='utf-8') as f: self._cv_skills = f.read()
                logger.info(f"Loaded CV Skills from {config.CV_SKILLS_PATH}")
            else: logger.warning(f"CV Skills file not found: {config.CV_SKILLS_PATH}")
        except Exception as e: logger.error(f"Error loading CV: {e}", exc_info=True)

    def start_new_interview_session(self):
        logger.info("GPU Processor: Starting new interview session data collection.")
        self.interview_active_on_gpu = True
        self.interview_start_time_unix = time.time()
        self.report_data_segments = []

        self._grouped_questions = []
        self._interviewee_detections_history = []
        self._dialogue_index_at_last_group_update = 0
        self._detection_index_at_last_group_update = 0
        self._combined_dialogue_for_eval = []
        self._latest_evaluation_feedback = None
        self._interviewer_suggestion = None

        self.topics_to_cover.clear()
        self._extract_topics_from_jd()
        initial_topic_list_for_ui = {topic: status["covered"] for topic, status in self.topics_to_cover.items()}
        # Reset new state
        self.evaluations_by_id.clear()
        self.generated_questions_history.clear()
        
        logger.info(f"GPU Processor ready for new interview. Emotion analysis: {self._emotion_analysis_enabled}")
        results = [
            ("server_message", f"GPU Processor ready for new interview. Emotion analysis initially {self._emotion_analysis_enabled}")
        ]
        if initial_topic_list_for_ui:
            results.append(("topics_full_update", initial_topic_list_for_ui))
        
        return results


    def _extract_topics_from_jd(self):
        """Uses an LLM to extract key topics from the job description."""
        if not self._job_description or not self._question_generation_model:
            logger.warning("Cannot extract topics: Job description or model not available.")
            return

        logger.info("Extracting key topics from Job Description...")
        system_prompt = """
You are an expert HR assistant. Your task is to read the following job description and extract a list of the 5-7 most important technical skills, concepts, or technologies a candidate should know.

**Instructions:**
- Identify the most critical and specific technical keywords (e.g., "Kubernetes", "System Design", "REST APIs", "Data Structures", "CI/CD").
- Avoid generic terms like "team player" or "problem solver".
- Output the list as a simple comma-separated string. Do not use numbers, bullets, or any other formatting.

**Example Input (Job Description):**
"...We are looking for a Senior Python Developer with experience in building scalable microservices using Django and Flask. The ideal candidate will have strong knowledge of system design, be proficient with Docker and Kubernetes for deployment, and understand CI/CD pipelines using Jenkins..."

**Example Output:**
Python, Django, System Design, Docker, Kubernetes, CI/CD, Microservices
"""
        try:
            messages = [("system", system_prompt), ("user", self._job_description)]
            response = self._question_generation_model.invoke(messages)
            topics = [topic.strip() for topic in response.strip().split(',') if topic.strip()]
            
            for topic in topics:
                if topic not in self.topics_to_cover:
                    self.topics_to_cover[topic] = {"covered": False}
            
            logger.info(f"Extracted topics: {list(self.topics_to_cover.keys())}")

        except Exception as e:
            logger.error(f"Error extracting topics from JD: {e}", exc_info=True)

    def update_topics_from_ui(self, update_payload: dict) -> list | None:
        """Handles manual topic updates from the interviewer UI."""
        action = update_payload.get("action")
        topic = update_payload.get("topic", "").strip()

        if not action or not topic:
            return None

        if action == "add":
            if topic not in self.topics_to_cover:
                self.topics_to_cover[topic] = {"covered": False}
                logger.info(f"Topic added by interviewer: {topic}")
        
        elif action == "remove":
            if topic in self.topics_to_cover:
                del self.topics_to_cover[topic]
                logger.info(f"Topic removed by interviewer: {topic}")

        elif action == "toggle":
            is_covered = update_payload.get("covered", False)
            if topic in self.topics_to_cover:
                self.topics_to_cover[topic]["covered"] = is_covered
                logger.info(f"Topic '{topic}' status manually set to: {'Covered' if is_covered else 'Not Covered'}")

        # Return the full, updated list to sync the UI
        current_topic_status = {t: s["covered"] for t, s in self.topics_to_cover.items()}
        return [("topics_full_update", current_topic_status)]
    
    
    def set_config(self, cfg: dict):
        logger.info(f"GPU worker: Received config update: {cfg}")
        if 'emotion_analysis' in cfg:
            self._emotion_analysis_enabled = bool(cfg['emotion_analysis'])
            logger.info(f"GPU worker: Emotion analysis set to {self._emotion_analysis_enabled}")

    def add_interviewer_suggestion(self, suggestion_text: str):
        if not self.interview_active_on_gpu: return
        if suggestion_text and suggestion_text.strip():
            self._interviewer_suggestion = suggestion_text.strip()
            logger.info(f"GPU worker: Stored interviewer suggestion: '{self._interviewer_suggestion}'")

    def add_detection(self, device_type: str, detection_type: str, label: str):
        if not self.interview_active_on_gpu: return
        if device_type == "Interviewee":
            current_ts = time.time()
            self._interviewee_detections_history.append({
                "timestamp_unix": current_ts,
                "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(current_ts)),
                "type": detection_type.replace('_', ' ').title(),
                "label": label
            })

    # --- MAJOR LOGIC REWRITE ---
    def add_transcript(self, device_type: str, transcript: str) -> list:
        if not self.interview_active_on_gpu: return []
        
        results = []
        current_ts = time.time()

        if transcript not in ["[No speech detected]", "[Speech too short]", "[Transcription Error]"]:
            self._combined_dialogue_for_eval.append({
                "speaker": device_type, 
                "text": transcript, 
                "timestamp_unix": current_ts,
                "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(current_ts))
            })
            
            # Topic coverage logic remains the same
            covered_topics = []
            transcript_lower = transcript.lower()
            for topic, status in self.topics_to_cover.items():
                if not status["covered"] and topic.lower() in transcript_lower:
                    status["covered"] = True
                    covered_topics.append(topic)
            
            if covered_topics:
                logger.info(f"GPU worker: Topics covered in transcript: {covered_topics}")
                results.append(("topics_update", covered_topics))

        # New, topic-based evaluation logic
        if device_type == "Interviewer":
            if transcript not in ["[No speech detected]", "[Speech too short]", "[Transcription Error]"]:
                if self.similarity_checker:
                    try:
                        is_topic_break = self._compare_questions(transcript)
                        
                        if is_topic_break:
                            logger.info("Topic break detected. Evaluating previous group.")
                            # The previous group is now complete. Trigger evaluation for it.
                            evaluation_results_for_ui = self._trigger_evaluation(is_final_segment=False)
                            if evaluation_results_for_ui:
                                results.extend(evaluation_results_for_ui)
                            
                            # Set the new bookmark for the start of the new topic's dialogue
                            self._dialogue_index_at_last_group_update = len(self._combined_dialogue_for_eval) - 1
                            self._detection_index_at_last_group_update = len(self._interviewee_detections_history)

                        # Always send the latest group structure to the UI
                        if self._grouped_questions:
                            results.append(("merged_groups", list(self._grouped_questions)))
                            
                    except Exception as e:
                        logger.error(f"GPU worker Grouping error: {e}", exc_info=True)
                        results.append(("server_message", f"GPU Grouping Error: {e}"))
        return results
    
    def _compare_questions(self, new_question: str) -> bool:
        """
        Compares a new question to the current group.
        Appends or creates a new group.
        Returns True if a topic break occurred, False otherwise.
        """
        # If no groups exist yet, this is the first question. Start the first group.
        if not self._grouped_questions:
            self._grouped_questions.append([new_question])
            # Set the initial bookmark. The dialogue was just added in add_transcript.
            self._dialogue_index_at_last_group_update = len(self._combined_dialogue_for_eval) - 1
            self._detection_index_at_last_group_update = len(self._interviewee_detections_history)
            logger.info(f"Started first question group: {[new_question]}")
            return False # Not a topic break, just the beginning.

        # Compare the new question to the last group
        last_group = self._grouped_questions[-1]
        merged_representation = " ".join(last_group)
        
        try:
            similarity_score = self.similarity_checker.compute_similarity(merged_representation, new_question)
            
            if similarity_score > 0.5:
                # SIMILAR: Append to the current group. This is NOT a topic break.
                last_group.append(new_question)
                logger.info(f"Appended to current group. New group is now: {last_group}")
                return False
            else:
                # NOT SIMILAR: This is a topic break. Start a new group.
                self._grouped_questions.append([new_question])
                logger.info(f"New topic detected. Started new group: {[new_question]}")
                return True

        except Exception as e:
            logger.error(f"GPU similarity error: {e}", exc_info=True)
            # On error, treat as a new topic to be safe
            self._grouped_questions.append([new_question])
            return True

    def _trigger_evaluation(self, is_final_segment: bool) -> list:
        ui_results = []
        self._latest_evaluation_feedback = None

        if not self._evaluation_model:
            logger.warning("Evaluation skipped: Evaluation model not loaded.")
            return ui_results
            
        # Determine which group and dialogue to evaluate
        if is_final_segment:
            # This is the final evaluation at the end of the interview for the last active topic.
            if not self._grouped_questions: return ui_results
            group_to_evaluate = self._grouped_questions[-1]
            dialogue_slice_start = self._dialogue_index_at_last_group_update
            detection_slice_start = self._detection_index_at_last_group_update
            logger.info(f"Triggering FINAL evaluation for group: {group_to_evaluate}")
        else:
            # This is a mid-interview evaluation triggered by a topic break.
            # We need to evaluate the group that JUST finished, which is the second-to-last one.
            if len(self._grouped_questions) < 2: return ui_results # Cannot evaluate if there's no preceding group.
            group_to_evaluate = self._grouped_questions[-2]
            # The dialogue for this group starts at the bookmark and ends right before the new question was added.
            dialogue_slice_start = self._dialogue_index_at_last_group_update
            detection_slice_start = self._detection_index_at_last_group_update
            logger.info(f"Triggering evaluation for completed group: {group_to_evaluate}")

        # Ensure there is new dialogue to evaluate
        if len(self._combined_dialogue_for_eval) <= dialogue_slice_start:
             logger.warning("Evaluation skipped: No new dialogue for the completed segment.")
             return ui_results

        # The dialogue for evaluation ends just before the last (new) interviewer question.
        # If it's the final segment, it includes everything until the end.
        end_index_offset = 0 if is_final_segment else -1
        dialogue_for_this_segment_struct = self._combined_dialogue_for_eval[dialogue_slice_start : end_index_offset]
        dialogue_for_llm_formatting = [f"{entry['speaker']}: {entry['text']}" for entry in dialogue_for_this_segment_struct]
        detections_for_this_segment_struct = self._interviewee_detections_history[detection_slice_start:]

        # Filter detections to only those within the dialogue's timeframe
        if dialogue_for_this_segment_struct:
            start_ts = dialogue_for_this_segment_struct[0]['timestamp_unix']
            end_ts = dialogue_for_this_segment_struct[-1]['timestamp_unix']
            detections_for_this_segment_struct = [
                d for d in self._interviewee_detections_history[detection_slice_start:] if start_ts <= d['timestamp_unix'] <= end_ts
            ]

        detections_for_llm_formatting_raw = []
        if self._emotion_analysis_enabled:
            detections_for_llm_formatting_raw = [(det['timestamp_unix'], det['type'], det['label']) for det in detections_for_this_segment_struct]

        try:
            evaluation_text = evaluate_response_with_context(
                self._evaluation_model,
                group_to_evaluate,
                dialogue_for_llm_formatting,
                detections_for_llm_formatting_raw
            )
            self._latest_evaluation_feedback = evaluation_text

            if evaluation_text and isinstance(evaluation_text, str) and \
               evaluation_text.strip() not in ["[Evaluation skipped: Insufficient context (need previous group and candidate response dialogue)].", "[Evaluation result was empty.]", "[Evaluation Error: LLM model not loaded in worker]"]:
                
                eval_id = f"eval_{time.time()}"
                self.evaluations_by_id[eval_id] = evaluation_text
                
                logger.info(f"GPU worker sending evaluation result to UI: {evaluation_text[:50]}...")
                ui_results.append(("evaluation", {"id": eval_id, "text": evaluation_text}))

                # Create the report segment
                report_dialogue = [{"speaker": entry["speaker"], "text": entry["text"]} for entry in dialogue_for_this_segment_struct if entry["speaker"] == "Interviewee"]
                report_detections = [{"type": det["type"], "label": det["label"]} for det in detections_for_this_segment_struct] if self._emotion_analysis_enabled else []
                report_segment_data = {
                    "question_group": [copy.deepcopy(group_to_evaluate)],
                    "dialogue": report_dialogue,
                    "detections": report_detections
                }
                self.report_data_segments.append(report_segment_data)
                logger.info(f"Report segment added. Total segments: {len(self.report_data_segments)}")
            else:
                logger.info(f"GPU worker: Evaluation returned boilerplate/error for UI: {evaluation_text}")
        except Exception as e:
            logger.error(f"GPU worker Error during evaluation call: {e}", exc_info=True)
            ui_results.append(("server_message", f"GPU Evaluation Call Error: {e}"))
        return ui_results
    # --- END MAJOR LOGIC REWRITE ---

    def generate_periodic_questions(self) -> list | None:
        if not self.interview_active_on_gpu: return None
        if self._question_generation_model is None:
            logger.error("Periodic question generation model not loaded.")
            return None
        
        logger.info("GPU worker: Triggering periodic multi-source question generation.")
        dialogue_context_struct = self._combined_dialogue_for_eval[-15:]
        dialogue_context_for_llm = "\n".join([f"{entry['speaker']}: {entry['text']}" for entry in dialogue_context_struct]) if dialogue_context_struct else None
        
        try:
            generated_questions_text = generate_questions_from_sources(
                self._question_generation_model,
                dialogue_context_for_llm, self._job_description, self._cv_skills,
                self._latest_evaluation_feedback, self._interviewer_suggestion
            )
            self._interviewer_suggestion = None 

            if generated_questions_text and isinstance(generated_questions_text, str) and \
               generated_questions_text.strip() not in ["[Question Generation skipped: No context available.]", "[Question Generation Error: LLM model not loaded]"]:
                
                generation_entry = {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "text": generated_questions_text.strip(),
                    "type": "Periodic"
                }
                self.generated_questions_history.append(generation_entry)
                return list(self.generated_questions_history)
            else:
                logger.info(f"Periodic QG returned boilerplate: {generated_questions_text}")
                return None
        except Exception as e:
            logger.error(f"GPU Periodic QG call error: {e}", exc_info=True)
            generation_entry = {"timestamp": time.strftime("%H:%M:%S"), "text": f"[Error: {e}]", "type": "Error"}
            self.generated_questions_history.append(generation_entry)
            return list(self.generated_questions_history)

    def generate_dig_deeper_questions(self, eval_id: str) -> list | None:
        if not self.interview_active_on_gpu: return None
        
        evaluation_text = self.evaluations_by_id.get(eval_id)
        if not evaluation_text:
            logger.warning(f"Could not find evaluation with ID {eval_id} for dig deeper.")
            return None

        if self._question_generation_model is None:
            logger.error("Dig Deeper question generation model not loaded.")
            return None

        try:
            generated_questions_text = generate_follow_up_questions_from_evaluation(
                self._question_generation_model,
                evaluation_text
            )

            if generated_questions_text and isinstance(generated_questions_text, str) and \
               generated_questions_text.strip() not in ["[Question Generation skipped: No evaluation context available.]", "[Question Generation Error: LLM model not loaded]"]:
                
                generation_entry = {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "text": generated_questions_text.strip(),
                    "type": "Dig Deeper"
                }
                self.generated_questions_history.append(generation_entry)
                return list(self.generated_questions_history)
            else:
                logger.info(f"Dig Deeper QG returned boilerplate: {generated_questions_text}")
                return None

        except Exception as e:
            logger.error(f"GPU Dig Deeper QG call error: {e}", exc_info=True)
            generation_entry = {"timestamp": time.strftime("%H:%M:%S"), "text": f"[Error: {e}]", "type": "Error"}
            self.generated_questions_history.append(generation_entry)
            return list(self.generated_questions_history)

    def compile_interview_report(self):
        logger.info("GPU Processor: Compiling final interview report.")
        
        # Check if there's a final, unevaluated segment left over.
        if self._grouped_questions and len(self._combined_dialogue_for_eval) > self._dialogue_index_at_last_group_update:
            logger.info("Compiling report: Processing final segment before packaging.")
            self._trigger_evaluation(is_final_segment=True)

        interview_end_time_unix = time.time()
        final_report_package = {
            "interview_id": time.strftime("%Y%m%d_%H%M%S", time.localtime(self.interview_start_time_unix if self.interview_start_time_unix else interview_end_time_unix)),
            "segments": copy.deepcopy(self.report_data_segments)
        }
        
        self.interview_active_on_gpu = False
        self.report_data_segments = [] 
        self.interview_start_time_unix = None
        
        logger.info(f"Final report compiled with {len(final_report_package['segments'])} segments.")
        return ("interview_report", final_report_package)


    def finalize_process_shutdown(self) -> list:
        logger.info("GPUTextProcessor finalizing for process shutdown...")
        if self.interview_active_on_gpu:
            logger.warning("GPU process shutting down while an interview was marked active. Report might be incomplete.")

        self._grouped_questions.clear()
        self._combined_dialogue_for_eval.clear()
        self._interviewee_detections_history.clear()
        logger.info("GPUTextProcessor shutdown finalization complete.")
        return []


# --- gpu_worker function (main loop for the GPU process) ---
def gpu_worker(gpu_input_queue, gpu_output_queue):
    if not logging.getLogger().hasHandlers():
        logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
    logger.info("GPU worker process started.")
    
    gpu_processor = GPUTextProcessor()
    last_question_generation_time = time.time()
    QUEUE_GET_TIMEOUT = 0.1

    initial_msgs = [
        ("server_message", f"GPU Worker: QG Model {config.QUESTION_GENERATION_MODEL_NAME} {'loaded.' if gpu_processor._question_generation_model else 'FAILED to load.'}"),
        ("server_message", f"GPU Worker: Eval Model {config.EVALUATION_MODEL_NAME} {'loaded.' if gpu_processor._evaluation_model else 'FAILED to load.'}"),
        ("server_message", f"GPU Worker: SimilarityChecker {'loaded.' if gpu_processor.similarity_checker else 'FAILED to load.'}"),
        ("server_message", f"GPU Worker: JD {'loaded.' if gpu_processor._job_description else 'NOT found.'}"),
        ("server_message", f"GPU Worker: CV {'loaded.' if gpu_processor._cv_skills else 'NOT found.'}")
    ]
    for msg_type, msg_payload in initial_msgs:
        try: gpu_output_queue.put_nowait((msg_type, msg_payload))
        except queue.Full: logger.warning(f"GPU output queue full, dropping initial status: {msg_payload}")

    while True:
        try:
            item = gpu_input_queue.get(timeout=QUEUE_GET_TIMEOUT)

            if item is None:
                logger.info("GPU worker received PROCESS shutdown signal. Finalizing...")
                break 

            if isinstance(item, tuple) and len(item) >= 1:
                message_type = item[0]
                payload = item[1] if len(item) > 1 else None

                if message_type == "start_interview_session":
                    logger.info("GPU worker: Received start_interview_session command.")
                    
                    initial_messages = gpu_processor.start_new_interview_session()
                    for msg_type, msg_payload in initial_messages:
                        try:
                            gpu_output_queue.put_nowait((msg_type, msg_payload))
                        except queue.Full:
                            logger.warning(f"GPU output Q full, dropping start session message: {msg_type}")
                    
                    gpu_output_queue.put_nowait(("initial_emotion_pref_on_start", gpu_processor._emotion_analysis_enabled))

                elif message_type == "compile_report_and_end_session":
                    logger.info("GPU worker: Received compile_report_and_end_session command.")
                    if gpu_processor.interview_active_on_gpu:
                        report_type, report_payload = gpu_processor.compile_interview_report()
                        gpu_output_queue.put_nowait((report_type, report_payload))
                    else:
                        gpu_output_queue.put_nowait(("server_message", "Report not generated: No active interview session on GPU."))

                elif message_type == "dig_deeper":
                    if gpu_processor.interview_active_on_gpu and isinstance(payload, str):
                        logger.info(f"GPU worker: Received dig_deeper command for eval_id: {payload}")
                        generated_history = gpu_processor.generate_dig_deeper_questions(payload)
                        if generated_history:
                            gpu_output_queue.put_nowait(("generated_questions", generated_history))

                elif message_type == "ui_topic_update":
                    if gpu_processor.interview_active_on_gpu and isinstance(payload, dict):
                        results = gpu_processor.update_topics_from_ui(payload)
                        if results:
                            for result_type, data in results:
                                try: gpu_output_queue.put_nowait((result_type, data))
                                except queue.Full: logger.warning(f"GPU output Q full, dropping {result_type}.")

                elif message_type == "transcript":
                    if gpu_processor.interview_active_on_gpu:
                        if isinstance(payload, tuple) and len(payload) == 2:
                            device_type, transcript = payload
                            results = gpu_processor.add_transcript(device_type, transcript)
                            for result_type, data in results:
                                try:
                                    gpu_output_queue.put_nowait((result_type, data))
                                except queue.Full:
                                    logger.warning(f"GPU output Q full, dropping transcript result: {result_type}")
                
                elif message_type == "detection":
                    if gpu_processor.interview_active_on_gpu:
                        if isinstance(payload, tuple) and len(payload) == 3:
                            device_type, detection_type, label = payload
                            gpu_processor.add_detection(device_type, detection_type, label)
                
                elif message_type == "set_config":
                    if isinstance(payload, dict): gpu_processor.set_config(payload)
                
                elif message_type == "interviewer_suggestion":
                    if gpu_processor.interview_active_on_gpu:
                        if isinstance(payload, str):
                            gpu_processor.add_interviewer_suggestion(payload)
                            gpu_output_queue.put_nowait(("server_message", f"GPU Worker: Suggestion rcvd: '{payload[:30].strip()}'"))
                else:
                    logger.warning(f"GPU worker received unknown message type: {message_type}")

        except queue.Empty:
            current_time = time.time()
            if gpu_processor.interview_active_on_gpu and \
               gpu_processor._question_generation_model and \
               current_time - last_question_generation_time >= config.GENERATION_INTERVAL_SECONDS:
                last_question_generation_time = current_time
                try:
                    generated_history = gpu_processor.generate_periodic_questions()
                    if generated_history:
                        gpu_output_queue.put_nowait(("generated_questions", generated_history))
                except Exception as e:
                    logger.error(f"GPU Timed QG error: {e}", exc_info=True)
                    gpu_output_queue.put_nowait(("server_message", f"GPU Timed QG Error: {e}"))
        except KeyboardInterrupt:
            logger.info("GPU worker received KeyboardInterrupt.")
            break
        except Exception as e:
            logger.error(f"GPU worker general error: {e}", exc_info=True)
            
    logger.info("GPU worker performing final process shutdown tasks...")
    final_results = gpu_processor.finalize_process_shutdown()
    for result_type, data in final_results:
        try: gpu_output_queue.put_nowait((result_type, data))
        except queue.Full: pass
    logger.info("GPU worker process finished.")