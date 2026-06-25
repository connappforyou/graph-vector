from services.text_loader import load_text
from services.neo4j_service import upload_document


def main():

    chunks = load_text("sample.txt")
    print(chunks)
    upload_document(
        "sample.txt",
        chunks,
    )


if __name__ == "__main__":
    main()