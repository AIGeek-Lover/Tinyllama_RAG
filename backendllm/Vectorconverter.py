
from unittest import loader
import langchain


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import embedding_model
from crud import client , COLLECTION_NAME # Import the Qdrant client from models.py
import uuid
from qdrant_client.models import PointStruct

file_path = "" # include the path of the document to create the vector database

def load_and_split_document(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Combine all pages into a single string
    full_text = " ".join([doc.page_content for doc in docs])

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
    texts = text_splitter.split_text(full_text)
    return texts

def convert_texts_to_vectors(file_path ):
    texts = load_and_split_document(file_path)
    embeddings = embedding_model.encode(texts, normalize_embeddings=True).tolist()
    return embeddings, texts

def store_vectors_in_qdrant(file_path):
    embeddings, texts = convert_texts_to_vectors(file_path)

    # Prepare batch of points
   
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={"text": text}
     )
         for text, embedding in zip(texts, embeddings)
    ]

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
   
store_vectors_in_qdrant(file_path)