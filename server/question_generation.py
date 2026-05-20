# question_generation.py
import os
import sys
import logging
from langchain_ollama import OllamaLLM

# Import configuration
import config

logger = logging.getLogger(__name__)


def extract_topics_from_job_description(model_instance: OllamaLLM, job_description_text: str) -> list[str]:
    """
    Uses an LLM to extract key technical skills and concepts from a job description.

    Args:
        model_instance (OllamaLLM): The loaded OllamaLLM instance.
        job_description_text (str): The text of the job description.

    Returns:
        list[str]: A list of extracted topic strings.
    """
    if not model_instance:
        logger.error("Topic extraction model not loaded.")
        return []
    if not job_description_text or not job_description_text.strip():
        return []

    logger.info("Extracting key topics from job description...")
    system_prompt = """
You are an AI assistant that extracts key technical skills, technologies, and concepts from a job description.
Your task is to identify the most important topics an interviewer should cover.

**Instructions:**
1. Read the job description carefully.
2. Identify the core technical requirements. Examples: programming languages (Python, Java), frameworks (Django, React), technologies (Kubernetes, Docker, AWS), concepts (System Design, REST APIs, CI/CD, Data Structures).
3. Return a simple comma-separated list of these topics.
4. Do NOT include any explanations, headings, or other text. Just the list.

**Example Input (Job Description):**
"...We are looking for a Senior Software Engineer with strong experience in Python and the Django framework. The ideal candidate will have a deep understanding of building scalable REST APIs and deploying them on AWS using Docker and Kubernetes. Experience with CI/CD pipelines is a plus."

**Example Output:**
Python, Django, REST APIs, AWS, Docker, Kubernetes, System Design, CI/CD
"""
    try:
        messages = [("system", system_prompt), ("user", job_description_text)]
        response = model_instance.invoke(messages)
        logger.info(f"Extracted topics: {response}")
        # Parse the comma-separated string into a clean list
        topics = [topic.strip() for topic in response.split(',') if topic.strip()]
        return topics
    except Exception as e:
        logger.error(f"Error during topic extraction from JD: {e}", exc_info=True)
        return []


def generate_follow_up_questions_from_evaluation(model_instance: OllamaLLM, evaluation_text: str) -> str | None:
    """
    Generates a targeted set of 5 follow-up questions based only on a specific piece of evaluation feedback.
    The questions are designed to range in difficulty.

    Args:
        model_instance (OllamaLLM): The loaded OllamaLLM instance.
        evaluation_text (str): The specific evaluation feedback to generate questions from.

    Returns:
        str | None: A string containing 5 numbered questions, or an error message.
    """
    if model_instance is None:
        logger.error("Follow-up question generation model not loaded.")
        return "[Question Generation Error: LLM model not loaded]"
    if not evaluation_text or not evaluation_text.strip():
        logger.warning("No evaluation text provided for follow-up question generation.")
        return "[Question Generation skipped: No evaluation context available.]"

    logger.info("Starting 'Dig Deeper' Question Generation from evaluation feedback...")

    system_prompt = """
You are a highly-skilled AI technical interviewer's assistant. Your task is to generate a set of targeted follow-up questions based *only* on the evaluation feedback provided to you about a candidate's previous answer.

**Your Goal:**
Help the interviewer probe deeper into the specific area mentioned in the evaluation.

**Crucial Instructions:**
1.  **Generate exactly 5 questions.**
2.  **The questions must progressively increase in difficulty.** Start with a simple clarification or definition (easy), move to application or comparison (medium), and end with a complex design, scenario, or trade-off question (hard).
3.  **Base your questions *exclusively* on the provided evaluation text.** Do not invent topics.
4.  **Output Format:** Provide only a numbered list of the 5 questions. Do NOT include any other text, preamble, headings, or explanations. Just the 5 questions.

**Example Input (Evaluation Feedback):**
"The candidate mentioned using Docker for containerization but their explanation of how Kubernetes builds on that was a bit generic. They didn't mention pods or services."

**Example Output:**
1. Can you briefly define what a "Pod" is in Kubernetes?
2. How does a Kubernetes "Service" provide a stable endpoint for a group of Pods?
3. Could you describe a scenario where you would use a "StatefulSet" instead of a "Deployment" for your Docker containers?
4. How would you manage configuration and secrets for a Dockerized application deployed on Kubernetes without hardcoding them into the image?
5. Imagine a microservices application running in Docker containers on Kubernetes is experiencing high latency. Describe the steps and tools you would use to diagnose the bottleneck, from the container level up to the Kubernetes networking layer.

---

Generate 5 follow-up questions with increasing difficulty based *only* on the following evaluation feedback:
"""
    try:
        messages = [("system", system_prompt), ("user", evaluation_text)]
        response = model_instance.invoke(messages)
        logger.info("'Dig Deeper' Question Generation completed.")
        return response.strip()
    except Exception as e:
        logger.error(f"Error invoking 'Dig Deeper' LLM: {e}", exc_info=True)
        return f"[Question Generation Error: {e}]"


def format_generation_context(dialogue_context: str | None, job_description: str | None, cv_skills: str | None, latest_evaluation: str | None, interviewer_suggestion: str | None) -> str:
    context_string = ""
    if dialogue_context and dialogue_context.strip():
        context_string += "### Recent Interview Dialogue:\n"
        context_string += dialogue_context.strip() + "\n"
    if job_description and job_description.strip():
        context_string += "\n### Relevant Job Description Details:\n"
        context_string += job_description.strip() + "\n"
    if cv_skills and cv_skills.strip():
        context_string += "\n### Candidate's CV Skills & Experience:\n"
        context_string += cv_skills.strip() + "\n"
    if latest_evaluation and latest_evaluation.strip():
        context_string += "\n### Previous Response Evaluation Feedback:\n"
        context_string += latest_evaluation.strip() + "\n"
    if interviewer_suggestion and interviewer_suggestion.strip():
        context_string += "\n### Interviewer's Specific Question Suggestion:\n"
        context_string += interviewer_suggestion.strip() + "\n"
    return context_string.strip()


def generate_questions_from_sources(model_instance: OllamaLLM, dialogue_context: str | None, job_description: str | None, cv_skills: str | None, latest_evaluation: str | None, interviewer_suggestion: str | None) -> str | None:
    if model_instance is None:
        logger.error("Question generation model not loaded.")
        return "[Question Generation Error: LLM model not loaded]"

    full_context = format_generation_context(dialogue_context, job_description, cv_skills, latest_evaluation, interviewer_suggestion)
    if not full_context:
        logger.info("No context available for question generation.")
        return "[Question Generation skipped: No context available.]"

    logger.info("Starting Periodic Question Generation from Sources...")
    
    system_prompt = f"""
You are an AI assistant specializing in generating technical interview questions. You are provided with several distinct sections of context: "Recent Interview Dialogue", "Relevant Job Description Details", "Candidate's CV Skills & Experience", "Previous Response Evaluation Feedback", and "Interviewer's Specific Question Suggestion".

Your primary goal is to generate a list of technical follow-up questions based *only* on the context sections that are provided.

**Special Instruction for Interviewer's Suggestion:**
If the "Interviewer's Specific Question Suggestion" section is provided, you MUST treat it as a direct command. Generate 2 questions based on the topic in the suggestion, even if no other context (like dialogue or evaluation) is present. This section is an independent source of questions and does not depend on the others.

**Crucial Instructions for Question Generation:**
- **Generate 2 questions for EACH context section that is PROVIDED.** If a section is missing in the input, do NOT generate questions for that section.
- **Total Questions:** Aim for 2 questions per provided section. If 5 sections are provided, generate exactly 10 questions. If 3 sections are provided, generate exactly 6 questions, and so on.
- **Difficulty per Section:** For EACH pair of questions generated from a single context section:
    - The first question (numbered 1) should be **easier**, focusing on basic understanding, recall, or simple clarification related to that source.
    - The second question (numbered 2) should be **medium to hard**, focusing on application, problem-solving, design, comparison, trade-offs, or deeper technical details related to that source.
- **Output Format:**
    - For each context section you generate questions from, create a heading using the exact format: "Based on [Source Name]:", where [Source Name] is one of "dialogue", "job description", "cv skills", "evaluation feedback", or "suggestion". Use the lowercase names specified here.
    - Immediately following each heading, list the two questions for that source, numbered 1 and 2.
    - Separate each question section with a blank line.
    - Do NOT include any other text, preamble, or explanations. Just the headings, numbers, and questions.
- **Content Rules:**
    - Questions MUST be directly related to the content in the corresponding section.
    - Avoid generating questions that are too similar across different sections if they stem from the same underlying concept. Rephrase or probe different angles.
    - If a provided context section is too vague or lacks technical detail to generate even 2 relevant questions, state this clearly under the heading for that section using the format: "No specific questions can be generated from this [Source Name] context."

---

Generate questions based on the following context sections (generate 2 questions for EACH section provided below, Q1 easy, Q2 medium/hard, using the specified output format):
"""
    try:
        messages = [("system", system_prompt), ("user", full_context)]
        response = model_instance.invoke(messages)
        logger.info("Periodic Question Generation completed.")
        response = response.strip()
        if response.lower().startswith("no specific follow-up") or response.lower().startswith("[question generation"):
            return response
        return response
    except Exception as e:
        logger.error(f"Error invoking Generation LLM: {e}", exc_info=True)
        return f"[Question Generation Error: {e}]"