from haystack import Pipeline
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever

from app.config import EMBED_MODEL, CHAT_MODEL, TOP_K
from app.ingest import get_document_store, get_uploaded_files, normalize_user_id
from app.prompts import RAG_PROMPT
from app.history import format_history_text, add_message
from app import state


def build_query_pipeline(user_id: str):
    query = Pipeline()
    document_store = get_document_store(user_id)

    text_embedder = SentenceTransformersTextEmbedder(model=EMBED_MODEL)
    text_embedder.warm_up()
    query.add_component("text_embedder", text_embedder)

    query.add_component(
        "retriever",
        ChromaEmbeddingRetriever(document_store=document_store, top_k=TOP_K),
    )

    query.add_component(
        "prompt_builder",
        ChatPromptBuilder(
            template=[ChatMessage.from_user(RAG_PROMPT)],
            required_variables=["question", "documents", "history_text"],
        ),
    )

    query.add_component(
        "llm",
        OpenAIChatGenerator(model=CHAT_MODEL),
    )

    query.connect("text_embedder.embedding", "retriever.query_embedding")
    query.connect("retriever.documents", "prompt_builder.documents")
    query.connect("prompt_builder.prompt", "llm.messages")

    return query


def get_query_pipeline(user_id: str):
    uid = normalize_user_id(user_id)
    if uid not in state.query_pipelines:
        state.query_pipelines[uid] = build_query_pipeline(uid)
    return state.query_pipelines[uid]


def reset_query_pipeline(user_id: str):
    uid = normalize_user_id(user_id)
    state.query_pipelines.pop(uid, None)


def is_file_list_question(question: str) -> bool:
    q = question.lower()
    triggers = [
        "which files",
        "what files",
        "uploaded files",
        "list files",
        "available files",
        "what documents",
        "which documents",
    ]
    return any(t in q for t in triggers)


def answer_file_list_question(user_id: str):
    files = get_uploaded_files(user_id)
    if not files:
        return "There are no uploaded files.", []
    return "Uploaded files:\n- " + "\n- ".join(files), []


def build_sources(retrieved_docs):
    sources = []
    seen = set()

    for doc in retrieved_docs:
        source = {
            "file": doc.meta.get("file_path", "unknown"),
            "page": doc.meta.get("page_number", "n/a"),
            "preview": (doc.content or "")[:250].replace("\n", " "),
        }

        key = (source["file"], source["page"], source["preview"])
        if key not in seen:
            seen.add(key)
            sources.append(source)

    return sources


def ask_rag_only(user_id: str, question: str):
    pipeline = get_query_pipeline(user_id)
    history_text = format_history_text(user_id, limit=6)

    result = pipeline.run(
        {
            "text_embedder": {"text": question},
            "prompt_builder": {
                "question": question,
                "history_text": history_text,
            },
        },
        include_outputs_from={"retriever", "llm"},
    )

    retrieved_docs = result["retriever"]["documents"]
    sources = build_sources(retrieved_docs)

    print("\nTop retrieved chunks:")
    if not retrieved_docs:
        print("No documents retrieved.")
    else:
        for i, doc in enumerate(retrieved_docs, start=1):
            source = doc.meta.get("file_path", "unknown")
            page = doc.meta.get("page_number", "n/a")
            preview = (doc.content or "")[:300].replace("\n", " ")
            print(f"\n[{i}] Source: {source}")
            print(f"    Page: {page}")
            print(f"    Preview: {preview}")

    answer = result["llm"]["replies"][0].text

    add_message(user_id, "user", question)
    add_message(user_id, "assistant", answer)

    return answer, sources


def ask_question(user_id: str, question: str):
    if is_file_list_question(question):
        answer, sources = answer_file_list_question(user_id)
        add_message(user_id, "user", question)
        add_message(user_id, "assistant", answer)
        return answer, sources

    return ask_rag_only(user_id, question)