from crud import client, COLLECTION_NAME
from logger import logger 
# ==========================
# Helper: retrieve chunks from Qdrant
# ==========================
import threading
from models import embedding_model
embedding_lock = threading.Lock()

def retrieve_relevant_chunks(query: str, top_k: int = 3):
    logger.info(f"Retrieving chunks for query: {query}")

    with embedding_lock:  # ensure thread-safe embedding
        query_vector = embedding_model.encode(query, normalize_embeddings=True).tolist()
    logger.info(f"Query vector length: {len(query_vector)}")

    try:
        search_result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            with_payload=True,
            limit=top_k
        ).points
        logger.info(f"Number of points returned1: {len(search_result)}")
        logger.info(f"Number of points returned1: {len(search_result)}")
    except Exception as e:
        logger.error(f"Error querying Qdrant: {e}")
        return ["Error retrieving chunks"]

    logger.info(f"Number of points returned2: {len(search_result)}")
    for i, p in enumerate(search_result):
        logger.info(f"Point {i}: payload keys = {list(p.payload.keys())}")

    chunks = [p.payload.get("text", "") for p in search_result if "text" in p.payload]
    if not chunks:
        logger.warning("No chunks found for this query.")
        return ["No relevant context found."]
    return chunks
