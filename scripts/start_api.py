#!/usr/bin/env python3
"""
Start the Finance Agent API server.
"""

import sys
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import uvicorn
from finance_agent.core.config import get_config
from finance_agent.core.logger import get_logger

logger = get_logger(__name__)


def main():
    """Start the API server."""
    config = get_config()
    
    logger.info("Starting Finance Agent API Server")
    logger.info(f"Host: {config.api.host}")
    logger.info(f"Port: {config.api.port}")
    logger.info(f"Environment: {config.app.environment}")
    logger.info(f"Debug: {config.app.debug}")
    
    try:
        uvicorn.run(
            "finance_agent.api.main:app",
            host=config.api.host,
            port=config.api.port,
            reload=config.api.reload and config.app.environment == "development",
            workers=1 if config.api.reload else config.api.workers,
            log_level="info" if config.app.debug else "warning"
        )
    except KeyboardInterrupt:
        logger.info("API server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start API server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()