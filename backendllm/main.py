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

mongo_uri = os.getenv("MONGO_URI")
mongo_client = MongoClient(mongo_uri)

db = mongo_client["miniproject"]
chat_collection = db["chat"]



SYSTEM_PROMPT = """
    You are a helpful assistant.

    Answer the user's question using ONLY the provided context.

    Rules:
      - Provide ONLY one final answer.
      - Do NOT generate additional questions.
      - Do NOT continue a Q&A conversation.
      - Be concise and clear.
      - If the answer is not in the context, say "I don't know".
    """
    # Step 2: Prepare LLM input using chat structure
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "<CONTEXT>\n{context}\n</CONTEXT>\n\nQuestion:\n{question}\n\nFinal Answer:"}
   
  ]
# ==========================
# Request model
# ==========================
class PromptRequest(BaseModel):
    prompt: str

@app.post("/generate")
async def generate(request: PromptRequest):

    prompt = request.prompt
    logger.info(f"Received prompt: {prompt}")

    # ==========================
    # Step 1: Retrieve Context
    # ==========================
    retrieved_chunks = await asyncio.to_thread(
        retrieve_relevant_chunks, prompt
    )

    context_text = "\n".join(retrieved_chunks)
    logger.info(f"Context text:\n{context_text}")

    # ==========================
    # Step 2: Build Messages (TinyLlama Chat Format)
    # ==========================
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"""
Context:
<CONTEXT>
{context_text}
</CONTEXT>

Question:
{prompt}

Final Answer:
"""
        }
    ]

    # ==========================
    # Step 3: Apply Chat Template
    # ==========================
    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(device)

    # ==========================
    # Step 4: Generate Response
    # ==========================
    outputs = await asyncio.to_thread(
        model.generate,
        input_ids=input_ids,
        max_new_tokens=256,
        do_sample=False   # TinyLlama RAG works better deterministic
    )

    # ==========================
    # Step 5: Decode Only New Tokens
    # ==========================
    response = tokenizer.decode(
        outputs[0][input_ids.shape[-1]:],
        skip_special_tokens=True
    ).strip()

    logger.info(f"Generated response: {response}")

    # ==========================
    # Step 6: Save To MongoDB
    # ==========================
    try:
        await asyncio.to_thread(
            chat_collection.insert_one,
            {"prompt": prompt, "response": response}
        )
        logger.info("Saved prompt and response to MongoDB")

    except Exception as e:
        logger.error(f"MongoDB save failed: {e}")

    return {"response": response}
