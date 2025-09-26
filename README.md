Multimodal Conversational Pipeline
This project implements a multi-turn, multimodal conversational pipeline that supports both audio and text input. It's built on a FastAPI backend and leverages a stack of open-source models for a complete end-to-end solution.

Features
Speech-to-Text (ASR): Transcribes user-provided audio files to text using the open-source Vosk library.

Multi-Turn LLM Chat: Uses a Hugging Face large language model to maintain conversation context with session-based memory.

Knowledge-Based Grounding (RAG): Responses are grounded in a local knowledge base (PDFs, Markdown, or text files) to prevent the LLM from hallucinating.

Text-to-Speech (TTS): Synthesizes the LLM's text response into an audio file using gTTS.

Session Management: Tracks conversation history and provides a full transcript for each session.

Reproducible Environment: Uses a .env file for easy configuration and setup.

Prerequisites
Python 3.8+

A Vosk model (e.g., vosk-model-en-us-0.22)

A Hugging Face account and API token

Setup and Run
Clone the repository (conceptual):

# This is a conceptual step as you are building the files
# git clone <repository-url>
# cd multimodal-pipeline

Install dependencies:

pip install -r requirements.txt

Configure environment variables:
Create a .env file in the project root with the following variables.

VOSK_MODEL_PATH: The local path to your Vosk model folder.

HF_TOKEN: Your Hugging Face API token for accessing the LLM.

Add knowledge base documents:
Place your .pdf, .md, or .txt files inside the knowledge_base directory. The RAG system will automatically index these documents when the application starts.

Run the FastAPI server:

uvicorn app:app --reload --host 0.0.0.0 --port 5000

The application will now be running on http://localhost:5000.

API Endpoints
The API is built with FastAPI and exposes the following endpoints:

POST /upload_audio
Transcribes an audio file and starts a new conversation session.

Input: A multipart form data with an audio file (audio).

Output: JSON containing the new session ID, transcription, and word-level timestamps.

{
  "session_id": "...",
  "transcription": "Hello, what is LangChain?",
  "timestamps": [{"text": "Hello,", "start": 0.0, "end": 2.3}]
}

POST /chat
Sends a text message to the LLM and gets a response.

Input: JSON with session_id and message.

Output: JSON with the LLM's text answer, a list of citations, and an optional URL to the synthesized audio response.

{
  "answer": "LangChain is an orchestration framework for LLMs.",
  "citations": [{"index": 0, "summary": "llm_notes.md"}],
  "audio_url": "/outputs/session123/answer_1.mp3"
}

GET /session/{id}
Retrieves the full conversation history for a given session ID.

Input: Session ID in the URL path.

Output: JSON representing the full transcript and logs, including speaker turns, text, and audio links.

GET /audio_inputs/{session_id}/{filename}
Retrieves a previously uploaded audio input file.

GET /outputs/{session_id}/{filename}
Retrieves a synthesized audio output file.
