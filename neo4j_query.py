from services.neo4j_service import (
    get_all_documents,
    get_all_chunks,
    get_document_chunks,
)


def main():

    print("1. List Documents")
    print("2. List All Chunks")
    print("3. View Document")

    choice = input("\nChoose: ")

    if choice == "1":

        docs = get_all_documents()

        print()

        for doc in docs:
            print(doc["document"])

    elif choice == "2":

        chunks = get_all_chunks()

        print()

        for chunk in chunks:

            print("=" * 60)

            print(chunk["id"])

            print(chunk["text"])

    elif choice == "3":

        document = input("Document name: ")

        chunks = get_document_chunks(document)

        print()

        for chunk in chunks:

            print("=" * 60)

            print(chunk["id"])

            print(chunk["text"])

    else:

        print("Invalid choice")


if __name__ == "__main__":
    main()