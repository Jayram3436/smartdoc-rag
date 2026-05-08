from loader import load_text
from chunker import chunk_text
from embedder import embed_documents, embed_query
from retriever import retrieve
from llm import generate_answer


def main():
    text = load_text("data/sample.txt")

    chunks = chunk_text(text)

    doc_vectors = embed_documents(chunks)

    while True:
        query = input("\nAsk a question (or type exit): ")

        if query.lower() == "exit":
            break

        query_vector = embed_query(query)

        retrieved_chunks = retrieve(
            chunks,
            doc_vectors,
            query_vector
        )

        context = "\n".join(retrieved_chunks)

        answer = generate_answer(context, query)

        print("\nRetrieved Context:\n")
        print(context)

        print("\nAnswer:\n")
        print(answer)


if __name__ == "__main__":
    main()