
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
import os 

# CREATES A LOCAL DATABASE FOR VECTORS USIN QDRAUNT

# Make sure the folder exists
db_path = "./qdrant_db"

os.makedirs(db_path, exist_ok=True)

# Initialize client
client = QdrantClient(path=db_path)
### VECTOR DATABASE SETUP WITH QDRANT
COLLECTION_NAME = "database_documents"
VECTOR_SIZE = 384  # MiniLM


# Create collection ONLY if missing
if COLLECTION_NAME not in [
    c.name for c in client.get_collections().collections
]:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )




