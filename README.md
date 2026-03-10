# Haystack Multi-User File QA Backend

A multi-user file question-answering backend built with **FastAPI**, **Haystack**, **Chroma**, and **OpenAI**.

This project allows each user to:

- upload files (`.pdf`, `.docx`, `.txt`, `.xlsx`)
- index and reindex files into a persistent vector store
- ask questions about uploaded files
- receive answers with source citations
- keep separate chat history
- delete individual files or all user data

---

## Features

- **Multi-user support**
  - each user has isolated uploads
  - each user has a separate Chroma collection
  - each user has separate chat history

- **File support**
  - PDF
  - DOCX
  - TXT
  - XLSX

- **Persistent retrieval**
  - embeddings are stored in Chroma
  - files are not re-embedded on every app startup

- **Question answering**
  - Haystack retrieval pipeline
  - OpenAI chat generation
  - source file and page citations in responses

- **Chat history**
  - recent conversation is stored in SQLite
  - recent history is included in prompts

- **Cleanup endpoints**
  - delete one file
  - delete all user data

---

## Tech Stack

- **FastAPI** for the backend API
- **Haystack** for document pipelines
- **Chroma** for persistent vector storage
- **Sentence Transformers** for embeddings
- **OpenAI** for answer generation
- **SQLite** for chat history

---

## Project Structure

```text
haystack-file-agent/
├─ app/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ state.py
│  ├─ prompts.py
│  ├─ ingest.py
│  ├─ ask.py
│  ├─ history.py
│  ├─ agent_app.py
│  ├─ main.py
│  └─ reindex.py
├─ data/
│  ├─ uploads/
│  ├─ chroma_db/
│  └─ app.db
├─ .env
├─ .env.example
├─ .gitignore
├─ requirements.txt
└─ README.md
```

# How It Works
## 1. Upload

A user uploads a file through the API.

## 2. Indexing

### The file is:

converted into Haystack documents

split into chunks

cleaned

embedded

stored in a user-specific Chroma collection

## 3. Asking Questions

### When a user asks a question:

the system loads that user’s vector store

retrieves the most relevant chunks

includes recent chat history

sends the prompt to OpenAI

returns the answer with source citations

## 4. History

User messages and assistant answers are stored in SQLite.