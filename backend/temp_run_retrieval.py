import sys
import os
import json
import warnings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from app.utils.ensemble import EnsembleRetriever

warnings.filterwarnings('ignore')

# Ensure we can import from 'app'
if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())

from app.services.rag_service import RAGService

print("Initializing RAG Service...")
rag = RAGService()

# Define a test query
QUERY = "Show me the total sales for Electronics in 2024"
print(f"\nTest Query: '{QUERY}'")

# --- 1. Similarity ---
print("\n--- 1. Similarity Search (Standard) ---")
docs = rag.vector_store.similarity_search(QUERY, k=3)
for i, doc in enumerate(docs):
    print(f"{i+1}. [{doc.metadata.get('type')}] {doc.page_content[:100].replace(chr(10), ' ')}...")

# --- 2. MMR ---
print("\n--- 2. MMR Search (Diversity) ---")
docs_mmr = rag.vector_store.max_marginal_relevance_search(QUERY, k=3)
for i, doc in enumerate(docs_mmr):
    print(f"{i+1}. [{doc.metadata.get('type')}] {doc.page_content[:100].replace(chr(10), ' ')}...")

# --- 3. Hybrid (BM25 + Vector) ---
print("\n--- 3. Hybrid Search (Ensemble) ---")
print("Building temporary BM25 index from source files (for demo)...")

# Re-load source data to build BM25 index
docs_for_bm25 = []
desc_path = os.path.join(os.getcwd(), "backend", "app", "models", "sales_inventory_description.json")
if os.path.exists(desc_path):
    with open(desc_path, 'r') as f:
         data = json.load(f)
         for table in data.get("tables", []):
             content = f"Table: {table['table_name']}\nDescription: {table['description']}"
             docs_for_bm25.append(Document(page_content=content, metadata={"type": "table_schema"}))

gold_path = os.path.join(os.getcwd(), "backend", "app", "data", "gold_sqls.json")
if os.path.exists(gold_path):
    with open(gold_path, 'r') as f:
        data = json.load(f)
        for item in data:
            content = f"Question: {item['question']}\nSQL: {item['sql']}"
            docs_for_bm25.append(Document(page_content=content, metadata={"type": "gold_sql"}))

if not docs_for_bm25:
    print("Error: Could not find source files to build BM25 index.")
else:
    # Initialize Retrievers
    bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
    bm25_retriever.k = 3
    
    vector_retriever = rag.vector_store.as_retriever(search_kwargs={"k": 3})

    # Create Ensemble
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )

    docs_hybrid = ensemble_retriever.invoke(QUERY)
    for i, doc in enumerate(docs_hybrid):
        print(f"{i+1}. [{doc.metadata.get('type')}] {doc.page_content[:100].replace(chr(10), ' ')}...")
