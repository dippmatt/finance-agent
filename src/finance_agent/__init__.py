"""
Finance Agent - ML-based Financial Advice Application

A sophisticated financial advice system that combines historical market data
with real-time web intelligence to provide actionable trading recommendations.
"""

__version__ = "0.1.0"
__author__ = "Finance Agent Team"
__email__ = "team@financeagent.com"

from .core.config import Config
from .core.logger import get_logger

__all__ = ["Config", "get_logger"]