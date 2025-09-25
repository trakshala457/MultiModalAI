import os
import uuid
import json
import time
import wave
import shutil
from pathlib import Path
from typing import Optional, List

import aiofiles
import torch

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# ASR & TTS Imports
from vosk import Model, KaldiRecognizer, SetLogLevel
from gtts import gTTS

# LangChain / embeddings / FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()
SetLogLevel(-1)

# -------------------------
# Config / paths
# -------------------------
BASE_DIR = Path(__file__).parent
AUDIO_INPUTS = BASE_DIR / "audio_inputs"
OUTPUTS = BASE_DIR / "outputs"
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge_base"

AUDIO_INPUTS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)
KNOWLEDGE_BASE_PATH.mkdir(parents=True, exist_ok=True)

VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH")
HF_LLM_MODEL = "mistralai/Mistral-7B-Instruct"
HF_EMBEDDINGS_MODEL = os.getenv("HUGGINGFACE_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HF_TOKEN = os.getenv("HF_TOKEN")

# In-memory session store
sessions = {}

# -------------------------
# Load Vosk model (sync)
# -------------------------
vosk_model = None
if VOSK_MODEL_PATH:
    try:
        vosk_model = Model(VOSK_MODEL_PATH)
        print("Vosk model loaded.")
    except Exception as e:
        print(f"Failed to load Vosk model at {VOSK_MODEL_PATH}: {e}")
else:
    print("VOSK_MODEL_PATH not set. Vosk won't load.")

# Initialize the Hugging Face Inference Client
try:
    client = InferenceClient(
        model=HF_LLM_MODEL,
        token=HF_TOKEN
    )
    print("Hugging Face Inference Client initialized.")
except Exception as e:
    print(f"Failed to initialize Hugging Face Inference Client: {e}")
    client = None

# -------------------------
# Helper functions
# -------------------------
def transcribe_audio_with_vosk(audio_file_path: Path):
    """Return transcription string and list of timestamps (word-level)."""
    if not vosk_model:
        raise HTTPException(status_code=503, detail="Vosk model not loaded.")
    wf = wave.open(str(audio_file_path), "rb")
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
        raise HTTPException(status_code=400, detail="Audio must be 16kHz, 16-bit, mono WAV.")
    rec = KaldiRecognizer(vosk_model, wf.getframerate())
    rec.SetWords(True)
    transcription = ""
    timestamps = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            text = res.get("text", "").strip()
            if text:
                transcription += text + " "
            for wd in res.get("result", []):
                timestamps.append({"text": wd.get("word"), "start": wd.get("start"), "end": wd.get("end")})
    final_res = json.loads(rec.FinalResult())
    text = final_res.get("text", "").strip()
    if text:
        transcription += text
    for wd in final_res.get("result", []):
        timestamps.append({"text": wd.get("word"), "start": wd.get("start"), "end": wd.get("end")})
    transcription = transcription.strip()
    return transcription, timestamps

def text_to_speech_with_gtts(text: str, output_file_path: Path):
    try:
        tts = gTTS(text=text, lang='en')
        tts.save(str(output_file_path))
        return True
    except Exception as e:
        print("gTTS error:", e)
        return False

# -------------------------
# RAG builder (can be re-run)
# -------------------------
rag_index = None
embeddings_model = None

def build_rag_index():
    global rag_index, embeddings_model
    try:
        # Docs loading and splitting remain the same
        docs = []
        for file in KNOWLEDGE_BASE_PATH.glob("*"):
            if file.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file))
                docs.extend(loader.load())
            elif file.suffix.lower() in [".md", ".txt"]:
                loader = UnstructuredMarkdownLoader(str(file))
                docs.extend(loader.load())
        if not docs:
            rag_index = None
            return None

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)

        # The embeddings model is still loaded locally
        embeddings_model = HuggingFaceEmbeddings(model_name=HF_EMBEDDINGS_MODEL)
        vectorstore = FAISS.from_documents(chunks, embeddings_model)
        rag_index = vectorstore
        print("RAG index built: ", len(chunks), "chunks")
        return rag_index
    except Exception as e:
        print("Failed to build RAG index:", e)
        rag_index = None
        return None

def generate_answer_with_rag(query: str):
    """Retrieves documents and generates an answer using the Inference Client."""
    if client is None:
        return None, []
    if not rag_index:
        return None, []

    # Retrieve documents from the local FAISS index
    retriever = rag_index.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    docs = retriever.get_relevant_documents(query)

    context_texts = [d.page_content for d in docs]
    context_combined = "\n\n---\n\n".join(context_texts)

    if not context_combined.strip():
        return "I can only answer questions related to the provided documents.", []

    # Build the prompt for the LLM
    prompt = (
        "You are an assistant. Answer the user's question based ONLY on the following context. "
        "If the answer is not in the context, reply exactly: 'I can only answer questions related to the provided documents.'\n\n"
        f"Context:\n{context_combined}\n\nUser question:\n{query}\n\nAnswer:"
    )
    
    # Use the Inference Client to get the response
    try:
        # Note: InferenceClient directly returns the generated text
        response = client.text_generation(prompt, max_new_tokens=256)
        
        # Hugging Face's API returns the full prompt + generated text, so we need to clean it up
        full_text = response
        answer = full_text[len(prompt):].strip()
        
        return answer, docs
    except Exception as e:
        print("Inference client error:", e)
        return None, []
# Initialize at startup
build_rag_index()

# -------------------------
# FastAPI app + models
# -------------------------
app = FastAPI(title="Multimodal Conversational Pipeline")

class Timestamps(BaseModel):
    text: str
    start: float
    end: float
class TranscriptionResponse(BaseModel):
    session_id: str
    transcription: str
    timestamps: List[Timestamps]
class ChatRequest(BaseModel):
    session_id: str
    message: str
class ChatResponse(BaseModel):
    answer: str
    citations: List[dict]
    audio_url: Optional[str]

@app.post("/upload_audio", response_model=TranscriptionResponse)
async def upload_audio(audio: UploadFile = File(...)):
    session_id = str(uuid.uuid4())
    session_dir = AUDIO_INPUTS / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    audio_path = session_dir / "input.wav"
    try:
        async with aiofiles.open(audio_path, "wb") as f:
            content = await audio.read()
            await f.write(content)
    except Exception as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save audio: {e}")
    try:
        transcription, timestamps = transcribe_audio_with_vosk(audio_path)
    except HTTPException as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise e
    except Exception as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))
    kb_file = KNOWLEDGE_BASE_PATH / f"{session_id}.txt"
    try:
        kb_text = f"Session ID: {session_id}\nUploaded at: {time.ctime()}\nTranscription:\n{transcription}\n"
        kb_file.write_text(kb_text, encoding="utf-8")
    except Exception as e:
        print("Failed to save transcript to knowledge base:", e)
    build_rag_index()
    sessions[session_id] = {
        "logs": [{
            "speaker": "user",
            "start": time.time(),
            "text": transcription,
            "timestamps": timestamps,
            "audio_url": f"/audio_inputs/{session_id}/input.wav"
        }],
        "history": []
    }
    return TranscriptionResponse(session_id=session_id, transcription=transcription, timestamps=timestamps)

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if request.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Invalid session_id")
    answer, docs = generate_answer_with_rag(request.message)
    citations = []
    if docs:
        for i, d in enumerate(docs):
            citations.append({"index": i, "summary": (d.metadata.get("source") if d.metadata else "unknown")})
    if answer is None:
        answer = "I can only answer questions related to the provided documents."
    session_out_dir = OUTPUTS / request.session_id
    session_out_dir.mkdir(parents=True, exist_ok=True)
    audio_filename = f"answer_{len(sessions[request.session_id]['history']) + 1}.mp3"
    audio_path = session_out_dir / audio_filename
    audio_success = text_to_speech_with_gtts(answer, audio_path)
    audio_url = f"/outputs/{request.session_id}/{audio_filename}" if audio_success else None
    sessions[request.session_id]["history"].append({"role": "user", "content": request.message})
    sessions[request.session_id]["history"].append({"role": "assistant", "content": answer})
    sessions[request.session_id]["logs"].append({
        "speaker": "assistant",
        "start": time.time(),
        "text": answer,
        "audio_url": audio_url
    })
    return ChatResponse(answer=answer, citations=citations, audio_url=audio_url)

@app.get("/session/{session_id}")
def get_session_transcript(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"logs": sessions[session_id]["logs"]}

@app.get("/audio_inputs/{session_id}/{filename}")
def get_audio_input(session_id: str, filename: str):
    path = AUDIO_INPUTS / session_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)

@app.get("/outputs/{session_id}/{filename}")
def get_output_file(session_id: str, filename: str):
    path = OUTPUTS / session_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)