from crud import client, COLLECTION_NAME
from models import embedding_model

# This is to test the local qdrant database connection
info = client.get_collection(COLLECTION_NAME)
print("Number of vectors stored:", info.points_count)

query = "how do we have ESG goals in businesses?"
query_vector = embedding_model.encode(query, normalize_embeddings=True)

search_result = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,   # ✅ must use 'query'
    with_payload=True,
    limit=3,
).points  # access the list of points

# Extract text from payload
chunks = [p.payload.get("text", "") for p in search_result if "text" in p.payload]

print("Top results:")
for c in chunks:
    print("-", c)
def log_qdrant_info():
    """Logs Qdrant collection details, including vector size."""
    try:
        collection_info = client.get_collection(COLLECTION_NAME)

        # Default vector size
        vector_size = None

        # Newer Qdrant versions: multiple vector fields
        if hasattr(collection_info, "vectors") and collection_info.vectors:
            vector_sizes = [v.size for v in collection_info.vectors.values()]
            vector_size = vector_sizes[0]  # take first vector field
            print(f"Vector sizes in collection: {vector_sizes}")
        # Older Qdrant versions
        elif hasattr(collection_info, "config") and hasattr(collection_info.config, "params"):
            vector_size = getattr(collection_info.config.params, "vector_size", None)

        points_count = getattr(collection_info, "points_count", 0)

        print(f"Qdrant collection '{COLLECTION_NAME}' info:")
        print(f" - Number of points stored: {points_count}")
        print(f" - Vector size: {vector_size}")

        if points_count > 0:
            sample_points = client.get_points(
                collection_name=COLLECTION_NAME,
                ids=[0]  # check point with ID 0 as a sample
            ).points
            for p in sample_points:
                print(f"Sample point ID {p.id}: payload keys={list(p.payload.keys())}")
        else:
            print(f"No points found in Qdrant collection '{COLLECTION_NAME}'.")

    except Exception as e:
        print("Failed to retrieve Qdrant collection info", e)
print("Checking Qdrant collection...")
log_qdrant_info()