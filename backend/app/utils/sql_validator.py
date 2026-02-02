"""
SQL validation utilities for safety and correctness checks.
Ensures generated SQL queries are safe to execute and syntactically valid.
"""

import re
from typing import List, Optional
from dataclasses import dataclass
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError


@dataclass
class ValidationResult:
    """Result of SQL validation."""
    valid: bool
    errors: List[str]
    warnings: List[str]
    
    def __bool__(self):
        return self.valid


class SQLValidator:
    """Validates SQL queries for safety and correctness."""
    
    # Dangerous SQL keywords that should be blocked
    BLOCKED_KEYWORDS = {
        'INSERT', 'UPDATE', 'DELETE', 'DROP', 'TRUNCATE', 
        'ALTER', 'CREATE', 'GRANT', 'REVOKE', 'EXECUTE',
        'EXEC', 'CALL', 'MERGE', 'REPLACE'
    }
    
    # Allowed tables in the schema
    ALLOWED_TABLES = {
        'date_dim', 'product_dim', 'store_dim', 'customer_dim',
        'sales_fact', 'inventory_fact'
    }
    
    @staticmethod
    def validate_syntax(sql: str) -> ValidationResult:
        """
        Validate SQL syntax by checking basic structure.
        
        Args:
            sql: SQL query string
            
        Returns:
            ValidationResult with syntax check results
        """
        errors = []
        warnings = []
        
        if not sql or not sql.strip():
            errors.append("SQL query is empty")
            return ValidationResult(valid=False, errors=errors, warnings=warnings)
        
        # Remove comments and extra whitespace
        sql_clean = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)
        sql_clean = re.sub(r'/\*.*?\*/', '', sql_clean, flags=re.DOTALL)
        sql_clean = sql_clean.strip()
        
        # Check for basic SQL structure
        if not sql_clean.upper().startswith('SELECT'):
            errors.append("Query must start with SELECT")
        
        # Check for balanced parentheses
        if sql_clean.count('(') != sql_clean.count(')'):
            errors.append("Unbalanced parentheses in query")
        
        # Check for suspicious patterns
        if ';' in sql_clean[:-1]:  # Allow trailing semicolon
            warnings.append("Multiple statements detected (only first will execute)")
        
        valid = len(errors) == 0
        return ValidationResult(valid=valid, errors=errors, warnings=warnings)
    
    @staticmethod
    def validate_safety(sql: str) -> ValidationResult:
        """
        Validate that SQL query is safe (read-only).
        
        Args:
            sql: SQL query string
            
        Returns:
            ValidationResult with safety check results
        """
        errors = []
        warnings = []
        
        # Convert to uppercase for keyword checking
        sql_upper = sql.upper()
        
        # Check for blocked keywords
        for keyword in SQLValidator.BLOCKED_KEYWORDS:
            # Use word boundaries to avoid false positives
            pattern = r'\b' + keyword + r'\b'
            if re.search(pattern, sql_upper):
                errors.append(f"Blocked keyword detected: {keyword}")
        
        # Check for SQL injection patterns
        suspicious_patterns = [
            r';\s*DROP',
            r';\s*DELETE',
            r'--\s*$',
            r'UNION\s+ALL\s+SELECT',
        ]
        
        for pattern in suspicious_patterns:
            if re.search(pattern, sql_upper):
                warnings.append(f"Suspicious pattern detected: {pattern}")
        
        valid = len(errors) == 0
        return ValidationResult(valid=valid, errors=errors, warnings=warnings)
    
    @staticmethod
    def validate_schema(sql: str, session=None) -> ValidationResult:
        """
        Validate that SQL query uses only allowed tables and columns.
        
        Args:
            sql: SQL query string
            session: SQLAlchemy session (optional, for deeper validation)
            
        Returns:
            ValidationResult with schema validation results
        """
        errors = []
        warnings = []
        
        # Extract table names from SQL
        # Simple pattern matching for FROM and JOIN clauses
        from_pattern = r'FROM\s+(\w+)'
        join_pattern = r'JOIN\s+(\w+)'
        
        sql_upper = sql.upper()
        tables_found = set()
        
        # Find tables in FROM clause
        from_matches = re.finditer(from_pattern, sql_upper)
        for match in from_matches:
            tables_found.add(match.group(1).lower())
        
        # Find tables in JOIN clauses
        join_matches = re.finditer(join_pattern, sql_upper)
        for match in join_matches:
            tables_found.add(match.group(1).lower())
        
        # Check if all tables are allowed
        invalid_tables = tables_found - SQLValidator.ALLOWED_TABLES
        if invalid_tables:
            errors.append(f"Invalid table(s): {', '.join(invalid_tables)}")
        
        # If session provided, try to explain the query
        if session:
            try:
                # Use EXPLAIN to validate query structure
                explain_query = f"EXPLAIN {sql}"
                session.execute(text(explain_query))
            except SQLAlchemyError as e:
                errors.append(f"Query validation failed: {str(e)}")
        
        valid = len(errors) == 0
        return ValidationResult(valid=valid, errors=errors, warnings=warnings)
    
    @staticmethod
    def validate_all(sql: str, session=None) -> ValidationResult:
        """
        Run all validation checks on SQL query.
        
        Args:
            sql: SQL query string
            session: SQLAlchemy session (optional)
            
        Returns:
            Combined ValidationResult
        """
        all_errors = []
        all_warnings = []
        
        # Run all validations
        syntax_result = SQLValidator.validate_syntax(sql)
        all_errors.extend(syntax_result.errors)
        all_warnings.extend(syntax_result.warnings)
        
        safety_result = SQLValidator.validate_safety(sql)
        all_errors.extend(safety_result.errors)
        all_warnings.extend(safety_result.warnings)
        
        schema_result = SQLValidator.validate_schema(sql, session)
        all_errors.extend(schema_result.errors)
        all_warnings.extend(schema_result.warnings)
        
        valid = len(all_errors) == 0
        return ValidationResult(valid=valid, errors=all_errors, warnings=all_warnings)
    
    @staticmethod
    def sanitize_sql(sql: str) -> str:
        """
        Clean and format SQL query.
        
        Args:
            sql: SQL query string
            
        Returns:
            Cleaned SQL query
        """
        # Remove markdown code blocks if present
        sql = re.sub(r'```sql\n?', '', sql)
        sql = re.sub(r'```\n?', '', sql)
        
        # Remove leading/trailing whitespace
        sql = sql.strip()
        
        # Ensure single semicolon at end
        sql = sql.rstrip(';') + ';'
        
        return sql
