import os
import sys

# Add the backend directory to sys.path to allow imports from app
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
sys.path.append(backend_dir)

from app.services.rag_service import RAGService
from app.core.config import settings

def main():
    print("Initializing RAG Service...")
    # Ensure OPENAI_API_KEY is set for this test if not in .env
    if not settings.OPENAI_API_KEY:
        print("Please set OPENAI_API_KEY in your .env file or environment variables.")
        # return # Proceeding might fail, but let's try or let the service handle it

    rag_service = RAGService()

    print("\n--- Ingesting Data ---")
    rag_service.ingest_data()

    print("\n--- Testing Retrieval ---")
    query = "Show me sales for Electronics in 2024"
    print(f"Query: {query}")
    
    results = rag_service.retrieve_context(query, k=3)
    
    print(f"\nFound {len(results)} relevant documents:")
    for i, doc in enumerate(results):
        print(f"\nDocument {i+1} ({doc.metadata.get('type', 'unknown')}):")
        print(f"Content:\n{doc.page_content}")
        print("-" * 20)

if __name__ == "__main__":
    main()
