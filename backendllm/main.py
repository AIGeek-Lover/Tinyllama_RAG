from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
import threading
import os

# Transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Embeddings
from sentence_transformers import SentenceTransformer

# Qdrant client
from crud import client, COLLECTION_NAME
from models import   model , tokenizer , device
# MongoDB
from pymongo import MongoClient

from logger import logger
from rag import retrieve_relevant_chunks
# ==========================
# FastAPI setup
# ==========================
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# TinyLlama LLM setup
# ==========================
cache_dir = './model_cache'
os.makedirs(cache_dir, exist_ok=True)


embedding_lock = threading.Lock()

# ==========================
# MongoDB setup
# ==========================
mongo_client = MongoClient("mongodb+srv://steveorange_db_user:0WoXmrEdZYWDrBdv@to.smk9nsv.mongodb.net/?appName=to")
db = mongo_client["miniproject"]
chat_collection = db["chat"]

# ==========================
# Request model
# ==========================
class PromptRequest(BaseModel):
    prompt: str


# ==========================
# Generate endpoint
# ==========================
@app.post("/generate")
async def generate(request: PromptRequest):
    prompt = request.prompt
    logger.info(f"Received prompt: {prompt}")

    # Step 1: Retrieve relevant chunks (async-safe)
    retrieved_chunks = await asyncio.to_thread(retrieve_relevant_chunks, prompt)
    context_text = "\n".join(retrieved_chunks)
    logger.info(f"Context text:\n{context_text}")

    # Step 2: Prepare LLM input using chat structure
    messages = [
        {"role": "system", "content": f"Use the following context to answer:\n{context_text}\n\nQuestion: {prompt}. If user's question is not related to the context, provide an answer that is not related to the context."},
        
    ]

    # Some tokenizers (like TinyLlama) have helper methods; otherwise manually concatenate
    # We'll prepare input manually for generality:
    input_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in messages])
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    # Step 3: Generate response asynchronously
    outputs = await asyncio.to_thread(
        model.generate,
        **inputs,
        max_new_tokens=250,
        do_sample=True,
        temperature=0.1
    )

    # Step 4: Decode only newly generated tokens
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    logger.info(f"Generated response: {response}")
    try :
        await asyncio.to_thread(chat_collection.insert_one, {"prompt": prompt, "response": response})
        logger.info("Saved prompt and response to MongoDB")
    except :
        logger.error("Could not save to MongoDB")
        pass
    # Step 6: Return response
    return {"response": response}
