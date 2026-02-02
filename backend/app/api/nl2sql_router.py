"""
FastAPI router for NL2SQL endpoints.
Provides API access to the NL2SQL agent for SQL generation and execution.
"""

from fastapi import APIRouter, HTTPException, Depends, status
from sqlalchemy.orm import Session

from app.schemas.nl2sql import (
    NL2SQLRequest,
    SQLResponse,
    SQLExecutionRequest,
    SQLExecutionResponse,
    ValidationRequest,
    ValidationResponse,
    ModelsResponse
)
from app.services.nl2sql_agent import NL2SQLAgent
from app.utils.sql_validator import SQLValidator
from app.core.database import get_db


router = APIRouter()


@router.post("/generate", response_model=SQLResponse, status_code=status.HTTP_200_OK)
async def generate_sql(request: NL2SQLRequest):
    """
    Generate SQL query from natural language question.
    
    Args:
        request: NL2SQLRequest containing question and model parameters
        
    Returns:
        SQLResponse with generated SQL and metadata
        
    Raises:
        HTTPException: If model initialization fails or generation errors occur
    """
    try:
        # Initialize agent with specified model
        agent = NL2SQLAgent(
            model_provider=request.model_provider,
            model_name=request.model_name,
            temperature=request.temperature
        )
        
        # Generate SQL
        result = agent.generate_sql(
            question=request.question,
            k_examples=request.k_examples,
            retrieval_strategy=request.retrieval_strategy
        )
        
        return SQLResponse(**result)
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"SQL generation failed: {str(e)}"
        )


@router.post("/generate-and-execute", response_model=SQLExecutionResponse, status_code=status.HTTP_200_OK)
async def generate_and_execute_sql(
    request: SQLExecutionRequest,
    db: Session = Depends(get_db)
):
    """
    Generate SQL query and execute it against the database.
    
    Args:
        request: SQLExecutionRequest with question and execution parameters
        db: Database session
        
    Returns:
        SQLExecutionResponse with SQL, results, and metadata
        
    Raises:
        HTTPException: If generation or execution fails
    """
    try:
        # Initialize agent
        agent = NL2SQLAgent(
            model_provider=request.model_provider,
            model_name=request.model_name
        )
        
        # Generate and execute SQL
        result = agent.generate_sql_with_execution(
            question=request.question,
            session=db,
            max_rows=request.max_rows,
            k_examples=request.k_examples
        )
        
        # Check for execution errors
        if 'error' in result:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result['error']
            )
        
        return SQLExecutionResponse(**result)
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"SQL execution failed: {str(e)}"
        )


@router.post("/validate", response_model=ValidationResponse, status_code=status.HTTP_200_OK)
async def validate_sql(request: ValidationRequest):
    """
    Validate a SQL query for syntax, safety, and schema correctness.
    
    Args:
        request: ValidationRequest with SQL query
        
    Returns:
        ValidationResponse with validation results
    """
    try:
        validator = SQLValidator()
        
        # Validate the SQL
        result = validator.validate_all(request.sql)
        
        # Sanitize the SQL
        sanitized = validator.sanitize_sql(request.sql)
        
        return ValidationResponse(
            valid=result.valid,
            errors=result.errors,
            warnings=result.warnings,
            sanitized_sql=sanitized
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Validation failed: {str(e)}"
        )


@router.get("/models", response_model=ModelsResponse, status_code=status.HTTP_200_OK)
async def list_available_models():
    """
    List all available LLM models grouped by provider.
    
    Returns:
        ModelsResponse with available models and defaults
    """
    try:
        models = NL2SQLAgent.get_available_models()
        return ModelsResponse(providers=models)
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve models: {str(e)}"
        )


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Health check endpoint for the NL2SQL service.
    
    Returns:
        Status information
    """
    try:
        # Try to initialize RAG service to check vector store
        from app.services.rag_service import RAGService
        rag = RAGService()
        
        return {
            "status": "healthy",
            "service": "nl2sql",
            "rag_initialized": True
        }
    except Exception as e:
        return {
            "status": "degraded",
            "service": "nl2sql",
            "rag_initialized": False,
            "error": str(e)
        }
