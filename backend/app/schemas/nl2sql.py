"""
Pydantic schemas for NL2SQL API requests and responses.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class NL2SQLRequest(BaseModel):
    """Request schema for SQL generation."""
    question: str = Field(..., description="Natural language question to convert to SQL")
    model_provider: str = Field(default="openai", description="LLM provider: openai, anthropic, google")
    model_name: str = Field(default="gpt-4-turbo", description="Specific model name")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="Temperature for LLM generation")
    k_examples: int = Field(default=3, ge=1, le=10, description="Number of example queries to retrieve")
    retrieval_strategy: str = Field(default="hybrid", description="Retrieval strategy: similarity, mmr, hybrid")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the total revenue in 2024?",
                "model_provider": "openai",
                "model_name": "gpt-4-turbo",
                "temperature": 0.0,
                "k_examples": 3,
                "retrieval_strategy": "hybrid"
            }
        }


class SQLResponse(BaseModel):
    """Response schema for SQL generation."""
    sql: str = Field(..., description="Generated SQL query")
    question: str = Field(..., description="Original question")
    confidence: Optional[float] = Field(None, description="Confidence score (if available)")
    context_used: Dict[str, int] = Field(..., description="Count of schemas and examples used")
    execution_time_ms: float = Field(..., description="Time taken to generate SQL in milliseconds")
    model_info: Dict[str, str] = Field(..., description="Information about the model used")
    validation: Dict[str, Any] = Field(..., description="Validation results")
    
    class Config:
        json_schema_extra = {
            "example": {
                "sql": "SELECT SUM(total_amount) FROM sales_fact WHERE date_key >= 20240101;",
                "question": "What is the total revenue in 2024?",
                "confidence": None,
                "context_used": {"schemas": 2, "examples": 3},
                "execution_time_ms": 1250.5,
                "model_info": {
                    "provider": "openai",
                    "model": "gpt-4-turbo",
                    "temperature": "0.0"
                },
                "validation": {
                    "valid": True,
                    "errors": [],
                    "warnings": []
                }
            }
        }


class SQLExecutionRequest(BaseModel):
    """Request schema for SQL generation and execution."""
    question: str = Field(..., description="Natural language question")
    model_provider: str = Field(default="openai", description="LLM provider")
    model_name: str = Field(default="gpt-4-turbo", description="Specific model name")
    max_rows: int = Field(default=100, ge=1, le=1000, description="Maximum number of rows to return")
    k_examples: int = Field(default=3, ge=1, le=10, description="Number of example queries to retrieve")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "Show me top 5 products by sales",
                "model_provider": "openai",
                "model_name": "gpt-4-turbo",
                "max_rows": 100,
                "k_examples": 3
            }
        }


class SQLExecutionResponse(BaseModel):
    """Response schema for SQL execution."""
    sql: str = Field(..., description="Generated SQL query")
    question: str = Field(..., description="Original question")
    results: List[Dict[str, Any]] = Field(..., description="Query results as list of dictionaries")
    row_count: int = Field(..., description="Number of rows returned")
    columns: List[str] = Field(..., description="Column names in result set")
    execution_time_ms: float = Field(..., description="Total time including generation and execution")
    model_info: Dict[str, str] = Field(..., description="Model information")
    
    class Config:
        json_schema_extra = {
            "example": {
                "sql": "SELECT product_name, SUM(quantity_sold) FROM sales_fact...",
                "question": "Show me top 5 products by sales",
                "results": [
                    {"product_name": "Product A", "total_sold": 1000},
                    {"product_name": "Product B", "total_sold": 850}
                ],
                "row_count": 5,
                "columns": ["product_name", "total_sold"],
                "execution_time_ms": 2150.3,
                "model_info": {"provider": "openai", "model": "gpt-4-turbo"}
            }
        }


class ValidationRequest(BaseModel):
    """Request schema for SQL validation."""
    sql: str = Field(..., description="SQL query to validate")
    
    class Config:
        json_schema_extra = {
            "example": {
                "sql": "SELECT * FROM sales_fact LIMIT 10;"
            }
        }


class ValidationResponse(BaseModel):
    """Response schema for SQL validation."""
    valid: bool = Field(..., description="Whether the SQL is valid")
    errors: List[str] = Field(default_factory=list, description="List of validation errors")
    warnings: List[str] = Field(default_factory=list, description="List of validation warnings")
    sanitized_sql: str = Field(..., description="Cleaned/formatted SQL")
    
    class Config:
        json_schema_extra = {
            "example": {
                "valid": True,
                "errors": [],
                "warnings": [],
                "sanitized_sql": "SELECT * FROM sales_fact LIMIT 10;"
            }
        }


class ModelInfo(BaseModel):
    """Information about available models."""
    provider: str = Field(..., description="Provider name")
    models: List[str] = Field(..., description="List of available model names")
    default: str = Field(..., description="Default model for this provider")


class ModelsResponse(BaseModel):
    """Response schema for listing available models."""
    providers: Dict[str, ModelInfo] = Field(..., description="Available models by provider")
    
    class Config:
        json_schema_extra = {
            "example": {
                "providers": {
                    "openai": {
                        "provider": "openai",
                        "models": ["gpt-4-turbo", "gpt-4", "gpt-3.5-turbo"],
                        "default": "gpt-4-turbo"
                    },
                    "anthropic": {
                        "provider": "anthropic",
                        "models": ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229"],
                        "default": "claude-3-5-sonnet-20241022"
                    }
                }
            }
        }
