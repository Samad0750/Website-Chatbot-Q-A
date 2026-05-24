from typing import Any


def display_sources(context_docs: list[Any]) -> None:
    unique_sources = set()

    for doc in context_docs:
        source = getattr(doc.metadata, "get", lambda key, default=None: default)("source", "Unknown Source")
        if isinstance(source, str) and source not in unique_sources:
            unique_sources.add(source)
            print(f"\nSource: {source}")


def display_retrieved_context(context_docs: list[Any], max_chars: int = 700) -> None:
    for index, doc in enumerate(context_docs, start=1):
        print(f"\nChunk {index}:\n")
        print(doc.page_content[:max_chars])
        print("\n" + "-" * 50)


def chat_loop(retrieval_chain) -> None:
    print("\n" + "=" * 70)
    print("ADVANCED WEBSITE RAG CHATBOT READY")
    print("=" * 70)
    print("\nType 'exit' to quit.\n")

    while True:
        query = input("\nYou: ")
        if query.strip().lower() == "exit":
            break

        try:
            response = retrieval_chain.invoke({"input": query})
            answer = response.get("answer", "No answer returned.")
            context_docs = response.get("context", [])

            print("\nAssistant:\n")
            print(answer)

            print("\n" + "=" * 70)
            print("SOURCES")
            print("=" * 70)
            display_sources(context_docs)

            print("\n" + "=" * 70)
            print("RETRIEVED CONTEXT")
            print("=" * 70)
            display_retrieved_context(context_docs)
        except Exception as exc:
            print(f"\nError: {exc}")
