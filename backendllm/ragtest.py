import langchain
import torch 
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
# Load model directly
print(torch.cuda.is_available())
from pydantic import BaseModel

from pymongo import MongoClient
import asyncio # needed for async operations with FastAPI 
from typing import Any

import logging
from models import embedding_model , model , tokenizer
import torch 
import os





# Define the cache directory
cache_dir = './model_cache'

# Check if the directory exists, if not, create it
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Different models use different tokenizers. For platforms such as open ai or llama, it comes as a package with the model. However, huggingface has a diverse range of models and the tokenizer needs to be specified.
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0" , cache_dir = cache_dir) # tokenizer converts text to tokens and vice versa ( allows the model to understand text)
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", cache_dir = cache_dir) # models predicts the next words. 


### Embedding model setup 

from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2" ,  cache_folder=cache_dir 
)
from crud import client, COLLECTION_NAME


logging.basicConfig(
    level=logging.INFO,  # Change to DEBUG for detailed logs
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)
# ==========================
# Function to retrieve relevant chunks
# ==========================
def retrieve_relevant_chunks(query: str, top_k: int = 3) :
    logger.debug("Encoding query for embeddings...")
    query_vector = embedding_model.encode(query, normalize_embeddings=True).tolist()
    logger.info(f"Query vector dimension: {len(query_vector)}")

    logger.debug("Searching vector DB...")
    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        with_payload=True,
        limit=top_k
    ).points

    chunks = [p.payload.get("text", "") for p in search_result if "text" in p.payload]
    logger.info(f"Retrieved {len(chunks)} chunks from vector DB.")
    if len(chunks) == 0:
        logger.warning(f"No relevant chunks found for query: '{query}'")
    return chunks if chunks else ["No relevant context found."]













# uri 
uri = "mongodb+srv://steveorange_db_user:0WoXmrEdZYWDrBdv@to.smk9nsv.mongodb.net/?appName=to"
client_mongo = MongoClient(uri)
# miniproject is the database name
db = client_mongo["miniproject"]
# chat is the collection name
chat = db["chat"]


# ==========================
# Initialize FastAPI app
# ==========================
app = FastAPI()

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# MongoDB setup
# ==========================

# ==========================
# Request model
# ==========================
class PromptRequest(BaseModel):
    prompt: str


async def generate(request: PromptRequest):
    # Extract the prompt from the request
    
    prompt = request.prompt

    # 1️⃣ Retrieve relevant chunks from Qdrant (top_k=3)
    # Using asyncio.to_thread so this blocking call does not freeze the server
    retrieved_chunks = await asyncio.to_thread(retrieve_relevant_chunks, prompt, 3)
    context_text = "\n".join(retrieved_chunks)

    # 2️⃣ Prepare chat messages
    # This chat structure helps the model know how to respond
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f"Use the following context to answer:\n{context_text}\n\nQuestion: {prompt}"}
    ]

    # 3️⃣ Apply chat template to prepare input for the model
    chat_template = tokenizer.apply_chat_template(
        messages,  # chat structure from above
        max_new_tokens=20,  # limit the response to 20 tokens
        add_generation_prompt=True,
        skip_special_tokens=True,  # ignores special tokens in the output such as /n
        tokenize=True,  # converts text to token IDs
        return_dict=True,  # returns as a dict instead of list
        return_tensors="pt",  # returns as PyTorch tensors
    )

    # Move tensors to the correct device
    chat_template = {k: v.to(device) for k, v in chat_template.items()}

    # 4️⃣ Generate response asynchronously
    # Using asyncio.to_thread to avoid blocking FastAPI
    outputs = await asyncio.to_thread(model.generate, **chat_template)

    # 5️⃣ Decode only the newly generated tokens
    # outputs[0] is the generated tokens
    # chat_template["input_ids"].shape[-1] gets the length of the input prompt
    response = tokenizer.decode(outputs[0][chat_template["input_ids"].shape[-1]:])

    # 6️⃣ Store the prompt and response in MongoDB
    # MongoDB stores data in JSON format
    await asyncio.to_thread(chat.insert_one, {"prompt": prompt, "response": response})

    # 7️⃣ Return the response to the frontend
    return {"response": response}
if __name__ == "__main__":
    async def test():
        result = await generate(
            PromptRequest(prompt="Why Cooperatives Are Organized ?")
        )
        print("\n--- RESPONSE FROM MODEL ---")
        print(result)

    asyncio.run(test())
    
