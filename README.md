# Building an Agentic RAG Pipeline (Local, Privacy-Friendly)

Retrieval-Augmented Generation (RAG) pipeline that decides when to retrieve from documents vs answer directly.

## What “Agentic RAG” means

A typical RAG system retrieves document snippets for almost every input (even simple greetings), while an agentic RAG system first decides whether retrieval is necessary.  
The key idea is a routing step: “search the docs” for document-grounded questions, otherwise “answer directly” for general chat/knowledge.

## Stack used

Builds a local pipeline with:
- Python + LangChain (orchestration)
- ChromaDB (vector store)
- HuggingFace sentence-transformers embeddings (`all-MiniLM-L6-v2`)
- A lightweight local LLM via Transformers pipeline (`google/flan-t5-base`)
- PDF loading via `pypdf` / LangChain’s `PyPDFLoader`

Everything runs locally so you don’t need API keys, emphasizing privacy-friendly setup.

## Install

The article installs these dependencies:

```bash
pip install langchain langchain-community langchain-chroma transformers sentence-transformers pypdf
