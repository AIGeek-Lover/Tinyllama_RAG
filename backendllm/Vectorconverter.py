import argparse
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.models import PointStruct

from models import embedding_model
from crud import client, COLLECTION_NAME


def load_and_split_document(file_path: str):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Combine all pages into a single string
    full_text = " ".join([doc.page_content for doc in docs])

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=0
    )
    texts = text_splitter.split_text(full_text)
    return texts


def convert_texts_to_vectors(file_path: str):
    texts = load_and_split_document(file_path)
    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()
    return embeddings, texts


def store_vectors_in_qdrant(file_path: str):
    embeddings, texts = convert_texts_to_vectors(file_path)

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

    print(f"✅ Stored {len(points)} chunks in Qdrant")


def main():
    parser = argparse.ArgumentParser(
        description="Convert PDF document into Qdrant vectors"
    )
    parser.add_argument(
        "--file_path",
        type=str,
        required=True,
        help="Path to the PDF document"
    )

    args = parser.parse_args()
    store_vectors_in_qdrant(args.file_path)


if __name__ == "__main__":
    main()
