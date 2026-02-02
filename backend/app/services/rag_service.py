import json
import os
from typing import List, Dict, Any
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from app.core.config import settings

class RAGService:
    def __init__(self):
        # Determine backend directory based on this file's location
        # This file is at: backend/app/services/rag_service.py
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        # Go up from services/ to app/ to backend/
        backend_dir = os.path.dirname(os.path.dirname(current_file_dir))
        
        self.persist_directory = os.path.join(backend_dir, "app", "data", "vector_store")
        
        # Ensure the directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Store backend_dir for use in ingest_data
        self.backend_dir = backend_dir

        # Initialize Embeddings
        if settings.OPENAI_API_KEY:
            self.embeddings = OpenAIEmbeddings(openai_api_key=settings.OPENAI_API_KEY)
        else:
            print("Warning: OPENAI_API_KEY not found. Switching to HuggingFaceEmbeddings (all-MiniLM-L6-v2).")
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
                self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            except ImportError:
                raise ImportError("Could not import HuggingFaceEmbeddings. Please install sentence-transformers and langchain-community.")

        self.vector_store = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name="nl2sql_context"
        )

    def ingest_data(self):
        """
        Ingests table descriptions and gold SQL pairs into the vector store.
        """
        documents = []

        # 1. Ingest Table Descriptions
        desc_path = os.path.join(self.backend_dir, "app", "models", "sales_inventory_description.json")
        if os.path.exists(desc_path):
            with open(desc_path, 'r') as f:
                data = json.load(f)
                for table in data.get("tables", []):
                    table_name = table["table_name"]
                    desc = table["description"]
                    columns_str = ", ".join([f"{col['column_name']} ({col['description']})" for col in table["columns"]])
                    
                    content = f"Table: {table_name}\nDescription: {desc}\nColumns: {columns_str}"
                    metadata = {"type": "table_schema", "table_name": table_name}
                    
                    documents.append(Document(page_content=content, metadata=metadata))
        else:
            print(f"Warning: {desc_path} not found.")

        # 2. Ingest Gold SQLs
        gold_path = os.path.join(self.backend_dir, "app", "data", "gold_sqls.json")
        if os.path.exists(gold_path):
            with open(gold_path, 'r') as f:
                data = json.load(f)
                for item in data:
                    question = item["question"]
                    sql = item["sql"]
                    
                    content = f"Question: {question}\nSQL: {sql}"
                    metadata = {"type": "gold_sql"}
                    
                    documents.append(Document(page_content=content, metadata=metadata))
        else:
            print(f"Warning: {gold_path} not found.")

        if documents:
            print(f"Adding {len(documents)} documents to vector store...")
            self.vector_store.add_documents(documents)
            # self.vector_store.persist() # Chroma 0.4+ persists automatically usually, but good to check version
            print("Ingestion complete.")
        else:
            print("No documents to ingest.")

    def retrieve_context(self, query: str, k: int = 3) -> List[Document]:
        """
        Retrieves relevant context (table schemas, SQL examples) for a given query.
        """
        return self.vector_store.similarity_search(query, k=k)
    
    def get_formatted_context(self, query: str, k: int = 3) -> Dict[str, str]:
        """
        Retrieve and format context for prompt injection.
        
        Args:
            query: Natural language question
            k: Number of documents to retrieve
            
        Returns:
            Dict with 'schemas' and 'examples' as formatted strings
        """
        docs = self.retrieve_context(query, k)
        
        schemas = []
        examples = []
        
        for doc in docs:
            doc_type = doc.metadata.get('type', '')
            if doc_type == 'table_schema':
                schemas.append(doc.page_content)
            elif doc_type == 'gold_sql':
                examples.append(doc.page_content)
        
        return {
            'schemas': '\n\n'.join(schemas) if schemas else 'No schema information retrieved.',
            'examples': '\n\n'.join(examples) if examples else 'No example queries available.',
            'schema_count': len(schemas),
            'example_count': len(examples)
        }
