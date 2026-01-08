



### Tiny Llama tokenizer and model 
from sentence_transformers import SentenceTransformer

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch 
import os
from logger import logger
# Define the cache directory
cache_dir = './model_cache'
# ==========================
# Logging setup
# ==========================


# Check if the directory exists, if not, create it
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

### Embedding model setup 


embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2" ,  cache_folder=cache_dir 
)
# ==========================
# Device setup
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Device for model: {device}")

# ==========================
# TinyLlama LLM setup
# ==========================
cache_dir = './model_cache'
os.makedirs(cache_dir, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", 
    cache_dir=cache_dir
)
model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", 
    cache_dir=cache_dir
)
model.to(device)
logger.info("TinyLlama loaded.")

# ==========================
# Embedding model setup
# ==========================
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    cache_folder=cache_dir
)
logger.info("Embedding model loaded.")