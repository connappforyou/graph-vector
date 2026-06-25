from services.text_loader import load_text
from services.embedding import create_embeddings
from services.qdrant_service import (
    create_collection,
    upload_vectors
)


def main():

    chunks = load_text("sample.txt")

    print(f"Chunks : {len(chunks)}")

    embeddings = create_embeddings(chunks)

    print(f"Embedding dimension : {len(embeddings[0])}")

    create_collection(len(embeddings[0]))

    upload_vectors(chunks, embeddings)
    print(chunks)
    print("Done")


if __name__ == "__main__":
    main()