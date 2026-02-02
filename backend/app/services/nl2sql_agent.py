"""
NL2SQL AI Agent Service.
Converts natural language questions to SQL queries using RAG and LLMs.
"""

import time
from typing import Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from app.services.rag_service import RAGService
from app.prompts.nl2sql_prompts import get_prompt_template
from app.utils.sql_validator import SQLValidator
from app.core.config import settings


class NL2SQLAgent:
    """
    AI Agent that converts natural language to SQL using RAG and LLMs.
    Supports multiple LLM providers with LangSmith tracing.
    """
    
    # Available models by provider
    AVAILABLE_MODELS = {
        'openai': {
            'models': ['gpt-4-turbo', 'gpt-4', 'gpt-3.5-turbo', 'gpt-4o', 'gpt-4o-mini'],
            'default': 'gpt-4-turbo'
        },
        'anthropic': {
            'models': ['claude-3-5-sonnet-20241022', 'claude-3-opus-20240229', 'claude-3-sonnet-20240229'],
            'default': 'claude-3-5-sonnet-20241022'
        },
        'google': {
            'models': ['gemini-1.5-pro', 'gemini-1.5-flash', 'gemini-pro'],
            'default': 'gemini-1.5-pro'
        }
    }
    
    def __init__(
        self,
        model_provider: str = "openai",
        model_name: Optional[str] = None,
        temperature: float = 0.0,
        enable_tracing: bool = True
    ):
        """
        Initialize the NL2SQL agent.
        
        Args:
            model_provider: LLM provider (openai, anthropic, google)
            model_name: Specific model name (uses default if None)
            temperature: Temperature for LLM generation (0.0 for deterministic)
            enable_tracing: Enable LangSmith tracing
        """
        self.model_provider = model_provider.lower()
        
        # Use default model if not specified
        if model_name is None:
            model_name = self.AVAILABLE_MODELS[self.model_provider]['default']
        
        self.model_name = model_name
        self.temperature = temperature
        self.enable_tracing = enable_tracing
        
        # Initialize RAG service
        self.rag_service = RAGService()
        
        # Initialize LLM
        self.llm = self._create_llm()
        
        # Initialize validator
        self.validator = SQLValidator()
    
    def _create_llm(self):
        """
        Create LLM instance based on provider and model.
        
        Returns:
            LangChain chat model instance
            
        Raises:
            ValueError: If provider is not supported or API key is missing
        """
        if self.model_provider == 'openai':
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            
            return ChatOpenAI(
                model=self.model_name,
                temperature=self.temperature,
                openai_api_key=settings.OPENAI_API_KEY
            )
        
        elif self.model_provider == 'anthropic':
            if not settings.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
            
            return ChatAnthropic(
                model=self.model_name,
                temperature=self.temperature,
                anthropic_api_key=settings.ANTHROPIC_API_KEY
            )
        
        elif self.model_provider == 'google':
            if not settings.GOOGLE_API_KEY:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")
            
            return ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=self.temperature,
                google_api_key=settings.GOOGLE_API_KEY
            )
        
        else:
            raise ValueError(
                f"Unsupported model provider: {self.model_provider}. "
                f"Supported providers: {list(self.AVAILABLE_MODELS.keys())}"
            )
    
    def generate_sql(
        self,
        question: str,
        k_examples: int = 3,
        retrieval_strategy: str = "similarity"
    ) -> Dict[str, Any]:
        """
        Generate SQL query from natural language question.
        
        Args:
            question: Natural language question
            k_examples: Number of examples to retrieve for context
            retrieval_strategy: Retrieval method (similarity, mmr, hybrid)
            
        Returns:
            Dictionary containing:
                - sql: Generated SQL query
                - question: Original question
                - context_used: Dict with schema and example counts
                - execution_time_ms: Time taken in milliseconds
                - model_info: Information about the model used
                - validation: Validation results
        """
        start_time = time.time()
        
        # Retrieve context from RAG
        context = self.rag_service.get_formatted_context(question, k=k_examples)
        
        # Select appropriate prompt template
        has_examples = context['example_count'] > 0
        prompt = get_prompt_template(has_examples=has_examples)
        
        # Build the chain
        chain = prompt | self.llm | StrOutputParser()
        
        # Generate SQL with LangSmith tracing
        if has_examples:
            sql = chain.invoke({
                'schemas': context['schemas'],
                'examples': context['examples'],
                'question': question
            })
        else:
            sql = chain.invoke({
                'schemas': context['schemas'],
                'question': question
            })
        
        # Clean and validate SQL
        sql_clean = self.validator.sanitize_sql(sql)
        validation_result = self.validator.validate_all(sql_clean)
        
        # Calculate execution time
        execution_time_ms = (time.time() - start_time) * 1000
        
        return {
            'sql': sql_clean,
            'question': question,
            'context_used': {
                'schemas': context['schema_count'],
                'examples': context['example_count']
            },
            'execution_time_ms': round(execution_time_ms, 2),
            'model_info': {
                'provider': self.model_provider,
                'model': self.model_name,
                'temperature': str(self.temperature)
            },
            'validation': {
                'valid': validation_result.valid,
                'errors': validation_result.errors,
                'warnings': validation_result.warnings
            }
        }
    
    def generate_sql_with_execution(
        self,
        question: str,
        session,
        max_rows: int = 100,
        k_examples: int = 3
    ) -> Dict[str, Any]:
        """
        Generate SQL and execute it, returning results.
        
        Args:
            question: Natural language question
            session: SQLAlchemy session for query execution
            max_rows: Maximum number of rows to return
            k_examples: Number of examples to retrieve
            
        Returns:
            Dictionary containing SQL, results, and metadata
        """
        start_time = time.time()
        
        # Generate SQL
        sql_result = self.generate_sql(question, k_examples=k_examples)
        
        # Check if SQL is valid
        if not sql_result['validation']['valid']:
            return {
                'sql': sql_result['sql'],
                'question': question,
                'results': [],
                'row_count': 0,
                'columns': [],
                'execution_time_ms': sql_result['execution_time_ms'],
                'model_info': sql_result['model_info'],
                'error': f"Invalid SQL: {', '.join(sql_result['validation']['errors'])}"
            }
        
        # Execute SQL
        try:
            from sqlalchemy import text
            
            # Add LIMIT if not present
            sql_to_execute = sql_result['sql']
            if 'LIMIT' not in sql_to_execute.upper():
                sql_to_execute = sql_to_execute.rstrip(';') + f' LIMIT {max_rows};'
            
            result = session.execute(text(sql_to_execute))
            
            # Fetch results
            rows = result.fetchall()
            columns = list(result.keys()) if rows else []
            
            # Convert to list of dicts
            results = [dict(zip(columns, row)) for row in rows]
            
            execution_time_ms = (time.time() - start_time) * 1000
            
            return {
                'sql': sql_result['sql'],
                'question': question,
                'results': results,
                'row_count': len(results),
                'columns': columns,
                'execution_time_ms': round(execution_time_ms, 2),
                'model_info': sql_result['model_info']
            }
            
        except Exception as e:
            execution_time_ms = (time.time() - start_time) * 1000
            return {
                'sql': sql_result['sql'],
                'question': question,
                'results': [],
                'row_count': 0,
                'columns': [],
                'execution_time_ms': round(execution_time_ms, 2),
                'model_info': sql_result['model_info'],
                'error': f"Execution error: {str(e)}"
            }
    
    @staticmethod
    def get_available_models() -> Dict[str, Dict[str, Any]]:
        """
        Get information about available models.
        
        Returns:
            Dictionary of available models by provider
        """
        return {
            provider: {
                'provider': provider,
                'models': info['models'],
                'default': info['default']
            }
            for provider, info in NL2SQLAgent.AVAILABLE_MODELS.items()
        }
