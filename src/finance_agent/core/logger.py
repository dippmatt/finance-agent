"""Logging configuration and utilities for the Finance Agent application."""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

from .config import get_config


def setup_logging(config_override: Optional[dict] = None) -> None:
    """Setup logging configuration."""
    config = get_config()
    logging_config = config.logging
    
    if config_override:
        # Override with provided config
        for key, value in config_override.items():
            setattr(logging_config, key, value)
    
    # Remove default handler
    logger.remove()
    
    # Add console handler
    logger.add(
        sys.stderr,
        format=logging_config.format,
        level=logging_config.level,
        colorize=True,
    )
    
    # Add file handler
    log_file = Path(logging_config.file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_file,
        format=logging_config.format,
        level=logging_config.level,
        rotation=logging_config.rotation,
        retention=logging_config.retention,
        compression="zip",
    )
    
    logger.info("Logging setup completed")


def get_logger(name: str = None) -> "logger":
    """Get a logger instance."""
    if name:
        return logger.bind(name=name)
    return logger


# Setup logging when module is imported
try:
    setup_logging()
except Exception as e:
    # Fallback to basic logging if setup fails
    logger.add(sys.stderr, level="INFO")
    logger.error(f"Failed to setup logging: {e}")
    logger.info("Using fallback logging configuration")