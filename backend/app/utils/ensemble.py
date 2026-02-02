from typing import List, Dict, Any, Optional
from collections import defaultdict

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

def weighted_reciprocal_rank(
    doc_lists: List[List[Document]],
    weights: List[float],
    c: int = 60,
) -> List[Document]:
    """
    Perform weighted Reciprocal Rank Fusion on multiple rank lists.
    """
    if len(doc_lists) != len(weights):
        raise ValueError(
            "Number of rank lists must be equal to the number of weights."
        )

    # Create a union of all unique documents in the input doc_lists
    all_documents = set()
    for doc_list in doc_lists:
        for doc in doc_list:
            all_documents.add(doc.page_content)

    rrf_score = defaultdict(float)

    for doc_list, weight in zip(doc_lists, weights):
        for rank, doc in enumerate(doc_list, start=1):
            rrf_score[doc.page_content] += weight / (rank + c)

    # Sort documents by their RRF score in descending order
    all_documents_map = {doc.page_content: doc for doc_list in doc_lists for doc in doc_list}
    sorted_documents = sorted(
        [all_documents_map[content] for content in rrf_score],
        key=lambda doc: rrf_score[doc.page_content],
        reverse=True,
    )

    return sorted_documents


class EnsembleRetriever(BaseRetriever):
    """Retriever that aggregates results from multiple retrievers."""

    retrievers: List[BaseRetriever]
    weights: List[float]
    c: int = 60

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        Get relevant documents for a given query.
        """
        
        # Fetch documents from all retrievers
        doc_lists = []
        for i, retriever in enumerate(self.retrievers):
            docs = retriever.invoke(
                query, 
                config={"callbacks": run_manager.get_child(f"retriever_{i+1}")} if run_manager else None
            )
            doc_lists.append(docs)

        # Apply RRF
        return weighted_reciprocal_rank(doc_lists, self.weights, c=self.c)
