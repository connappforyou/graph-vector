# from services.embedding import create_query_embedding
# from services.qdrant_service import search_vectors


# def main():

#     query = input("Enter your question: ")

#     query_embedding = create_query_embedding(query)
#     print(query_embedding)
#     results = search_vectors(query_embedding)

#     print("\nTop Matches\n")
#     print("=" * 50)

#     for i, result in enumerate(results, start=1):

#         print(f"\nResult {i}")
#         print(f"Score : {result.score:.4f}")
#         print(result.payload["text"])
#         print("-" * 50)


# if __name__ == "__main__":
#     main()

from services.embedding import create_query_embedding
from services.qdrant_service import search_vectors
from services.llm import ask_llm


def main():

    question = input("Enter your question: ")

    query_embedding = create_query_embedding(question)

    results = search_vectors(query_embedding)

    print("\nRetrieved Chunks")
    print("=" * 60)

    contexts = []

    for i, result in enumerate(results, start=1):

        text = result.payload["text"]

        contexts.append(text)

        print(f"\nChunk {i}")
        print(f"Score : {result.score:.4f}")
        print(text)
        print("-" * 60)

    print("\nGenerating answer using llm...\n")

    answer = ask_llm(question, contexts)

    print("=" * 60)
    print("Answer")
    print("=" * 60)
    print(answer)


if __name__ == "__main__":
    main()
