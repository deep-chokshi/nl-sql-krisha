"""
Prompt templates for NL2SQL agent.
Defines system prompts, schema formatting, and example templates for SQL generation.
"""

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate


# System prompt defining the agent's role and rules
SYSTEM_PROMPT = """You are an expert PostgreSQL database query writer with deep knowledge of SQL syntax and best practices.

Your task is to convert natural language questions into syntactically correct and efficient PostgreSQL queries.

CRITICAL RULES:
1. Generate ONLY the SQL query - no explanations, markdown formatting, or additional text
2. Use ONLY the tables and columns provided in the schema information
3. Follow the patterns shown in the example queries
4. Use proper PostgreSQL syntax (not MySQL, SQLite, or other variants)
5. Use table aliases (t1, t2, t3, etc.) for clarity when using JOINs
6. Always use explicit JOIN syntax (not comma-separated tables in FROM clause)
7. Use appropriate aggregation functions (SUM, COUNT, AVG, MAX, MIN) when needed
8. Handle date/time comparisons correctly using PostgreSQL date functions
9. Use LIMIT for queries that might return many rows
10. Ensure all column references are qualified with table names or aliases

SCHEMA CONVENTIONS:
- date_dim: Use for any date-based filtering or grouping
- product_dim: Product information (name, category, brand, pricing)
- store_dim: Store information (location, type: online/offline)
- customer_dim: Customer demographics and loyalty tiers
- sales_fact: Transaction-level sales data
- inventory_fact: Daily inventory snapshots

Remember:
- JOIN fact tables to dimension tables using the appropriate foreign keys
- Use WHERE for filtering, HAVING for filtering aggregated results
- The day_of_week convention is: 0 = Monday, 1 = Tuesday, ..., 6 = Sunday
- Store types in store_dim.store_type are lowercase: 'online' or 'offline'
"""


# Template for formatting table schemas
SCHEMA_CONTEXT_TEMPLATE = """
=== DATABASE SCHEMA ===

{schemas}

=== END SCHEMA ===
"""


# Template for formatting golden SQL examples
EXAMPLES_CONTEXT_TEMPLATE = """
=== EXAMPLE QUERIES ===

{examples}

=== END EXAMPLES ===
"""


# Main prompt template combining all components
MAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", SCHEMA_CONTEXT_TEMPLATE),
    ("human", EXAMPLES_CONTEXT_TEMPLATE),
    ("human", "Question: {question}\n\nGenerate the PostgreSQL query:"),
])


# Simplified prompt for when no examples are retrieved
SIMPLE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", SCHEMA_CONTEXT_TEMPLATE),
    ("human", "Question: {question}\n\nGenerate the PostgreSQL query:"),
])


def format_schema_context(schemas: str) -> str:
    """Format schema information for prompt injection."""
    return SCHEMA_CONTEXT_TEMPLATE.format(schemas=schemas)


def format_examples_context(examples: str) -> str:
    """Format golden SQL examples for prompt injection."""
    return EXAMPLES_CONTEXT_TEMPLATE.format(examples=examples)


def get_prompt_template(has_examples: bool = True) -> ChatPromptTemplate:
    """
    Get the appropriate prompt template based on whether examples are available.
    
    Args:
        has_examples: Whether retrieved examples are available
        
    Returns:
        ChatPromptTemplate for SQL generation
    """
    return MAIN_PROMPT if has_examples else SIMPLE_PROMPT
