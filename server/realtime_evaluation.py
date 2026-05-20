# realtime_evaluation.py
import os
import sys
from langchain_ollama import OllamaLLM
import time # Import time for timestamp formatting in context

# --- Configuration ---
# --- Initialize Evaluation Model ---
# The model is now initialized within the GPU worker process (in GPUTextProcessor.__init__)
# Remove the global initialization and the misleading print.
# print(f"Evaluation Model ({EVALUATION_MODEL_NAME}) will be initialized in the GPU worker process.")


def format_evaluation_context(previous_question_group: list, candidate_dialogue: list, candidate_detections: list):
    """
    Formats the input context (previous questions, dialogue, detections) into a string
    suitable for the evaluation LLM prompt.

    Args:
        previous_question_group (list): A list of strings representing the questions in the group
                                        the candidate just responded to.
        candidate_dialogue (list): A list of strings representing the combined dialogue
                                   segments ("Speaker: text") since the previous group.
        candidate_detections (list): A list of tuples (timestamp, detection_type, label)
                                     for detections from the Interviewee during the relevant period.
                                     This list is empty if emotion analysis is disabled.

    Returns:
        str: A formatted string representing the context for the LLM.
    """
    context_string = "### Previous Question Group:\n"
    if previous_question_group:
        for i, q in enumerate(previous_question_group):
            context_string += f"- {q}\n"
    else:
        context_string += "No specific previous question group provided.\n"

    context_string += "\n### Recent Conversation During Response Period:\n"
    if candidate_dialogue:
        # Print dialogue as is (already formatted "Speaker: text")
        context_string += "\n".join(candidate_dialogue) + "\n"
    else:
        context_string += "No discernible conversation during this response period.\n"

    # --- Conditionally include detections ---
    # The list `candidate_detections` passed to this function is already filtered by the caller
    # based on the emotion analysis flag. We just format whatever list we receive.
    context_string += "\n### Candidate's State (Emotions/Tone during response):\n"
    if candidate_detections:
        formatted_detections = []
        for ts, det_type, label in candidate_detections:
             try:
                 # Format timestamp nicely for the LLM context
                 timestamp_str = time.strftime("%H:%M:%S", time.localtime(ts))
                 display_type = det_type.replace('_', ' ').title()
                 formatted_detections.append(f"[{timestamp_str}] {display_type}: {label}")
             except Exception as e:
                  print(f"Error formatting detection timestamp/type: {e}", file=sys.stderr)
                  formatted_detections.append(f"[Timestamp Error] {det_type}: {label}") # Fallback
        context_string += "\n".join(formatted_detections) + "\n"
    else:
        # Explicitly state if detections were not included (either none occurred or disabled)
        context_string += "No specific emotional or tone detections recorded during this period (or analysis disabled).\n"

    return context_string

# Modify the function to accept the model instance
def evaluate_response_with_context(model_instance: OllamaLLM, previous_question_group: list, candidate_dialogue: list, candidate_detections: list) -> str:
    """
    Uses the LLM to provide a real-time evaluation of the candidate's response
    to the previous question group, considering their dialogue and state.

    Args:
        model_instance (OllamaLLM): The loaded OllamaLLM instance to use.
        previous_question_group (list): The questions in the group.
        candidate_dialogue (list): Combined dialogue segments ("Speaker: text") since the last group update.
        candidate_detections (list): Interviewee's detections (timestamp, type, label) since the last group update.
                                     This list is empty if emotion analysis is disabled *by the caller*.

    Returns:
        str: The evaluation text from the LLM, or an error message.
    """
    if model_instance is None:
        return "[Evaluation Error: LLM model not loaded in worker]"

    # Check for sufficient context *before* calling LLM
    has_previous_group = bool(previous_question_group)
    has_candidate_dialogue = any(line.startswith("Interviewee: ") and line.replace("Interviewee: ", "", 1).strip() for line in candidate_dialogue)

    # Evaluation only makes sense if there was a previous group and some response from the candidate
    if not has_previous_group or not has_candidate_dialogue:
         return "[Evaluation skipped: Insufficient context (need previous group and candidate response dialogue)]."


    print("Starting Real-time Evaluation Generation...")

    system_prompt = """
You are an AI interviewer assistant specialized in providing concise, real-time evaluation of a candidate's response to the PREVIOUS question group. You are provided with the questions from that group, the recent conversation dialogue (including interviewer and interviewee turns) since that group was identified, and potentially their detected emotions/tone during that same period.

Your task is to analyze this context and provide a brief, actionable evaluation focusing on:
- **Relevance and Clarity:** Did the candidate directly address the questions? Was their response clear and easy to understand?
- **Technical Depth:** Based on the interviewee's dialogue snippets, how well did they demonstrate technical understanding related to the questions? Did they provide specific examples or explanations?
- **Candidate State (optional but helpful):** If detection data is provided, how did their detected emotions or tone relate to their response? (e.g., seemed confident, hesitant, engaged). Mention this aspect *only if detection data is present and relevant*.
- **Areas for Improvement/Next Steps:** Briefly suggest what could be probed further, or if the answer was lacking.

**Input Context Format (You will receive this after the prompt):**
### Previous Question Group:
- [Question 1]
- [Question 2]
...

### Recent Conversation During Response Period:
[Speaker: dialogue line 1]
[Speaker: dialogue line 2]
...

### Candidate's State (Emotions/Tone during response):
[Timestamp] [Detection Type]: [Label]
[Timestamp] [Detection Type]: [Label]
...
(This section might explicitly state if detection data was not available or analysis disabled)

**Output Format:**
Provide a brief paragraph (2-4 sentences) summarizing the evaluation. Start directly with the evaluation text. Do NOT include any explanations, preamble, or comments in your output. Just the evaluation text.

---

Please provide a real-time evaluation based on the following context:
"""

    # Format the specific context for this evaluation
    context_for_llm = format_evaluation_context(previous_question_group, candidate_dialogue, candidate_detections)

    try:
        # Invoke the LLM using the provided model instance
        messages = [("system", system_prompt), ("user", context_for_llm)] # Send as messages for chat model compatibility
        response = model_instance.invoke(messages)
        print("Real-time Evaluation completed.")

        # Clean up the response string if necessary
        response = response.strip()

        if not response:
             return "[Evaluation result was empty.]"

        return response

    except Exception as e:
        print(f"Error invoking Evaluation LLM: {e}", file=sys.stderr)
        return f"[Evaluation Error: {e}]"

# Example usage is commented out as it's safer to test LLM within the worker context.