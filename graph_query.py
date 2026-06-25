from services.graph_llm import generate_cypher
from services.neo4j_service import execute_query
from services.llm import ask_llm


def main():

    question = input("Ask: ")

    cypher = generate_cypher(question)

    print("\nGenerated Cypher\n")
    print(cypher)

    results = execute_query(cypher)

    print("\nNeo4j Results\n")
    print(results)

    answer = ask_llm(
        question,
        [str(results)]
    )

    print("\nAnswer\n")
    print(answer)


if __name__ == "__main__":
    main()