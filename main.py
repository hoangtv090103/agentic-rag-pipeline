import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

def load_docs(folder_path):
    docs = []
    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(folder_path, file))
            docs.extend(loader.load())
    
    return docs

docs = load_docs(input("Enther folder path you wanna RAG: "))

print("PDF Pages Loaded:", len(docs))

# Split PDFs into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    # Notice chunk_overlap=80. 
    # Instead of just cutting the text, we let the chunks overlap a bit. 
    # This way, sentences aren’t split in half at the edge of a chunk, so the meaning (or semantic context) is preserved across breaks.
    chunk_overlap=80
)

chunks = text_splitter.split_documents(docs)
print("Chunks Created:", len(chunks))

# Embeddings
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Save texts int o Chroma vector DB
texts = [c.page_content for c in chunks]
db = Chroma(
    collection_name="rag_store",
    embedding_function=embedding_model
)
db.add.texts(texts)

retriever = db.as_retriever(search_kwargs={"k": 3})

# Local LLM
llm = pipeline(
    "text2text-generation",
    # Flan-T5 is a “seq2seq” model. 
    # It’s great at following instructions like “Summarize this” or “Answer this,” 
    # which makes it ideal for RAG tasks even though it’s smaller.
    model="google/flan-t5-base",
    max_new_tokens=150
)

def agent_controller(query):
    q = query.lower()
    # Instead of sending everything to the database, this controller analyzes the user’s intent
    if any(word in q for word in ["pdf", "document", "data", "summarize", "information", "find"]):
        return "search"
    return "direct"