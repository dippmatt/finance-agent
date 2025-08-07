"""Configuration management for the Finance Agent application."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, validator


class DatabaseConfig(BaseModel):
    """Database configuration settings."""
    
    vector_db: Dict[str, Any] = Field(default_factory=dict)
    relational_db: Dict[str, Any] = Field(default_factory=dict)


class DataSourceConfig(BaseModel):
    """Data source configuration settings."""
    
    financial: Dict[str, Any] = Field(default_factory=dict)
    web_intelligence: Dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """ML model configuration settings."""
    
    embedding: Dict[str, Any] = Field(default_factory=dict)
    financial_predictor: Dict[str, Any] = Field(default_factory=dict)
    trustworthiness_scorer: Dict[str, Any] = Field(default_factory=dict)
    recommendation_engine: Dict[str, Any] = Field(default_factory=dict)


class APIConfig(BaseModel):
    """API configuration settings."""
    
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    reload: bool = True
    cors_origins: List[str] = Field(default_factory=list)


class LoggingConfig(BaseModel):
    """Logging configuration settings."""
    
    level: str = "INFO"
    format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}"
    file: str = "./logs/finance_agent.log"
    rotation: str = "1 day"
    retention: str = "30 days"


class MonitoringConfig(BaseModel):
    """Monitoring configuration settings."""
    
    mlflow: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class TrainingConfig(BaseModel):
    """Training configuration settings."""
    
    historical_data: Dict[str, Any] = Field(default_factory=dict)
    web_data: Dict[str, Any] = Field(default_factory=dict)
    pipeline: Dict[str, Any] = Field(default_factory=dict)


class AppConfig(BaseModel):
    """Application configuration settings."""
    
    name: str = "Finance Agent"
    version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True


class Config(BaseModel):
    """Main configuration class for the Finance Agent application."""
    
    app: AppConfig = Field(default_factory=AppConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    data_sources: DataSourceConfig = Field(default_factory=DataSourceConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    
    @classmethod
    def load_from_yaml(cls, config_path: Optional[str] = None) -> "Config":
        """Load configuration from YAML file."""
        if config_path is None:
            # Default to configs/config.yaml relative to project root
            project_root = Path(__file__).parent.parent.parent.parent
            config_path = project_root / "configs" / "config.yaml"
        
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        
        return cls(**config_data)
    
    @classmethod
    def load_from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        # This can be extended to load from environment variables
        config_path = os.getenv("FINANCE_AGENT_CONFIG")
        return cls.load_from_yaml(config_path)
    
    def get_project_root(self) -> Path:
        """Get the project root directory."""
        return Path(__file__).parent.parent.parent.parent
    
    def get_data_dir(self) -> Path:
        """Get the data directory."""
        return self.get_project_root() / "data"
    
    def get_logs_dir(self) -> Path:
        """Get the logs directory."""
        return self.get_project_root() / "logs"
    
    def ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        directories = [
            self.get_data_dir(),
            self.get_data_dir() / "raw",
            self.get_data_dir() / "processed",
            self.get_data_dir() / "external",
            self.get_data_dir() / "vector_db",
            self.get_logs_dir(),
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.load_from_yaml()
        _config.ensure_directories()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config