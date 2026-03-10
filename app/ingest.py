import re
import shutil
from pathlib import Path

from haystack import Pipeline, component
from haystack.components.converters import (
    PyPDFToDocument,
    DOCXToDocument,
    TextFileToDocument,
    XLSXToDocument,
)
from haystack.components.preprocessors import DocumentPreprocessor
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack.dataclasses import Document

from haystack_integrations.document_stores.chroma import ChromaDocumentStore

from app.config import EMBED_MODEL, UPLOADS_DIR, CHROMA_BASE_DIR
from app import state


def normalize_user_id(user_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", user_id.strip())
    return cleaned or "default"


def get_user_upload_dir(user_id: str) -> Path:
    uid = normalize_user_id(user_id)
    path = UPLOADS_DIR / uid
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_user_chroma_dir(user_id: str) -> Path:
    uid = normalize_user_id(user_id)
    path = CHROMA_BASE_DIR / uid
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_collection_name(user_id: str) -> str:
    return f"uploaded_files_{normalize_user_id(user_id)}"


def get_document_store(user_id: str):
    uid = normalize_user_id(user_id)
    if uid not in state.document_stores:
        state.document_stores[uid] = ChromaDocumentStore(
            persist_path=str(get_user_chroma_dir(uid)),
            collection_name=get_collection_name(uid),
        )
    return state.document_stores[uid]


def reset_user_store(user_id: str):
    uid = normalize_user_id(user_id)
    state.document_stores.pop(uid, None)
    state.query_pipelines.pop(uid, None)


@component
class MetadataCleaner:
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]):
        cleaned_docs = []

        for doc in documents:
            clean_meta = {}
            for key, value in (doc.meta or {}).items():
                if isinstance(value, (str, int, float, bool)):
                    clean_meta[key] = value
            doc.meta = clean_meta
            cleaned_docs.append(doc)

        return {"documents": cleaned_docs}


def get_uploaded_files(user_id: str):
    upload_dir = get_user_upload_dir(user_id)
    return sorted([p.name for p in upload_dir.iterdir() if p.is_file()])


def _collect_supported_files(user_id: str):
    upload_dir = get_user_upload_dir(user_id)

    pdf_files = [str(p) for p in upload_dir.glob("*.pdf")]
    docx_files = [str(p) for p in upload_dir.glob("*.docx")]
    txt_files = [str(p) for p in upload_dir.glob("*.txt")]
    xlsx_files = [str(p) for p in upload_dir.glob("*.xlsx")]

    return pdf_files, docx_files, txt_files, xlsx_files


def build_indexing_pipeline(user_id: str):
    indexing = Pipeline()
    document_store = get_document_store(user_id)

    indexing.add_component("pdf_converter", PyPDFToDocument())
    indexing.add_component("docx_converter", DOCXToDocument())
    indexing.add_component("txt_converter", TextFileToDocument())
    indexing.add_component("xlsx_converter", XLSXToDocument())

    indexing.add_component(
        "preprocessor",
        DocumentPreprocessor(
            split_by="word",
            split_length=120,
            split_overlap=30,
        ),
    )

    indexing.add_component("meta_cleaner", MetadataCleaner())

    embedder = SentenceTransformersDocumentEmbedder(model=EMBED_MODEL)
    embedder.warm_up()
    indexing.add_component("embedder", embedder)

    indexing.add_component(
        "writer",
        DocumentWriter(
            document_store=document_store,
            policy=DuplicatePolicy.OVERWRITE,
        ),
    )

    indexing.connect("pdf_converter.documents", "preprocessor.documents")
    indexing.connect("docx_converter.documents", "preprocessor.documents")
    indexing.connect("txt_converter.documents", "preprocessor.documents")
    indexing.connect("xlsx_converter.documents", "preprocessor.documents")
    indexing.connect("preprocessor.documents", "meta_cleaner.documents")
    indexing.connect("meta_cleaner.documents", "embedder.documents")
    indexing.connect("embedder.documents", "writer.documents")

    return indexing


def ingest_all_files(user_id: str):
    pdf_files, docx_files, txt_files, xlsx_files = _collect_supported_files(user_id)
    total_files = len(pdf_files) + len(docx_files) + len(txt_files) + len(xlsx_files)

    if total_files == 0:
        print(f"No supported files found for user '{user_id}'")
        return

    pipeline = build_indexing_pipeline(user_id)

    pipeline.run(
        {
            "pdf_converter": {"sources": pdf_files},
            "docx_converter": {"sources": docx_files},
            "txt_converter": {"sources": txt_files},
            "xlsx_converter": {"sources": xlsx_files},
        }
    )

    print(f"Indexed {total_files} files for user '{user_id}'.")


def delete_user_file(user_id: str, filename: str):
    upload_dir = get_user_upload_dir(user_id)
    file_path = upload_dir / filename

    if not file_path.exists() or not file_path.is_file():
        return False

    file_path.unlink()
    return True


def delete_all_user_files(user_id: str):
    upload_dir = get_user_upload_dir(user_id)
    chroma_dir = get_user_chroma_dir(user_id)

    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir, ignore_errors=True)

    reset_user_store(user_id)