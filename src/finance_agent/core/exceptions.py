"""Custom exceptions for the Finance Agent application."""


class FinanceAgentError(Exception):
    """Base exception class for Finance Agent."""
    
    def __init__(self, message: str, error_code: str = None) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class DataSourceError(FinanceAgentError):
    """Exception raised for data source related errors."""
    
    def __init__(self, message: str, source: str = None, error_code: str = None) -> None:
        super().__init__(message, error_code)
        self.source = source


class ModelError(FinanceAgentError):
    """Exception raised for model related errors."""
    
    def __init__(self, message: str, model_name: str = None, error_code: str = None) -> None:
        super().__init__(message, error_code)
        self.model_name = model_name


class WebScrapingError(DataSourceError):
    """Exception raised for web scraping related errors."""
    
    def __init__(self, message: str, url: str = None, error_code: str = None) -> None:
        super().__init__(message, source="web_scraping", error_code=error_code)
        self.url = url


class EmbeddingError(ModelError):
    """Exception raised for embedding related errors."""
    
    def __init__(self, message: str, error_code: str = None) -> None:
        super().__init__(message, model_name="embedding", error_code=error_code)


class PredictionError(ModelError):
    """Exception raised for prediction related errors."""
    
    def __init__(self, message: str, model_name: str = None, error_code: str = None) -> None:
        super().__init__(message, model_name=model_name, error_code=error_code)


class DatabaseError(FinanceAgentError):
    """Exception raised for database related errors."""
    
    def __init__(self, message: str, operation: str = None, error_code: str = None) -> None:
        super().__init__(message, error_code)
        self.operation = operation


class ValidationError(FinanceAgentError):
    """Exception raised for validation related errors."""
    
    def __init__(self, message: str, field: str = None, error_code: str = None) -> None:
        super().__init__(message, error_code)
        self.field = field