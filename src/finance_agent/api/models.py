"""Pydantic models for API requests and responses."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class FinancialAdviceRequest(BaseModel):
    """Request model for financial advice."""
    
    symbols: List[str] = Field(..., description="List of stock/ETF symbols to analyze")
    investment_amount: float = Field(..., gt=0, description="Investment amount in USD")
    risk_tolerance: str = Field(..., description="Risk tolerance: low, medium, high")
    investment_horizon: str = Field(..., description="Investment horizon: short, medium, long")
    preferences: Optional[Dict[str, Any]] = Field(None, description="Additional preferences")


class PredictionRequest(BaseModel):
    """Request model for price predictions."""
    
    symbol: str = Field(..., description="Stock/ETF symbol")
    prediction_horizon: int = Field(1, ge=1, le=30, description="Prediction horizon in days")
    include_sentiment: bool = Field(True, description="Include sentiment analysis")


class RecommendationRequest(BaseModel):
    """Request model for investment recommendations."""
    
    user_id: Optional[int] = Field(None, description="User ID for personalized recommendations")
    user_profile: Optional[Dict[str, Any]] = Field(None, description="User profile information")
    n_recommendations: int = Field(10, ge=1, le=50, description="Number of recommendations")
    categories: Optional[List[str]] = Field(None, description="Investment categories to filter")


class MarketAnalysisRequest(BaseModel):
    """Request model for market analysis."""
    
    symbols: Optional[List[str]] = Field(None, description="Specific symbols to analyze")
    sectors: Optional[List[str]] = Field(None, description="Sectors to analyze")
    analysis_type: str = Field("comprehensive", description="Type of analysis")


class FinancialAdviceResponse(BaseModel):
    """Response model for financial advice."""
    
    advice: str = Field(..., description="Generated financial advice")
    recommendations: List[Dict[str, Any]] = Field(..., description="Investment recommendations")
    risk_assessment: Dict[str, Any] = Field(..., description="Risk assessment")
    market_outlook: Dict[str, Any] = Field(..., description="Market outlook")
    confidence_score: float = Field(..., ge=0, le=1, description="Confidence in the advice")
    timestamp: datetime = Field(..., description="Timestamp of the advice")


class PredictionResponse(BaseModel):
    """Response model for price predictions."""
    
    symbol: str = Field(..., description="Stock/ETF symbol")
    current_price: float = Field(..., description="Current price")
    predicted_price: float = Field(..., description="Predicted price")
    price_change: float = Field(..., description="Predicted price change")
    price_change_percent: float = Field(..., description="Predicted price change percentage")
    confidence_score: float = Field(..., ge=0, le=1, description="Prediction confidence")
    factors: List[Dict[str, Any]] = Field(..., description="Factors influencing the prediction")
    timestamp: datetime = Field(..., description="Prediction timestamp")


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    
    recommendations: List[Dict[str, Any]] = Field(..., description="List of recommendations")
    total_count: int = Field(..., description="Total number of recommendations")
    timestamp: datetime = Field(..., description="Recommendation timestamp")


class MarketAnalysisResponse(BaseModel):
    """Response model for market analysis."""
    
    overall_sentiment: str = Field(..., description="Overall market sentiment")
    market_trends: List[Dict[str, Any]] = Field(..., description="Current market trends")
    sector_analysis: Dict[str, Any] = Field(..., description="Sector-wise analysis")
    key_events: List[Dict[str, Any]] = Field(..., description="Key market events")
    risk_factors: List[str] = Field(..., description="Current risk factors")
    opportunities: List[str] = Field(..., description="Current opportunities")
    timestamp: datetime = Field(..., description="Analysis timestamp")


class NewsAnalysisRequest(BaseModel):
    """Request model for news analysis."""
    
    symbols: Optional[List[str]] = Field(None, description="Filter news by symbols")
    keywords: Optional[List[str]] = Field(None, description="Filter news by keywords")
    hours_back: int = Field(24, ge=1, le=168, description="Hours to look back for news")
    max_articles: int = Field(50, ge=1, le=200, description="Maximum number of articles")


class NewsAnalysisResponse(BaseModel):
    """Response model for news analysis."""
    
    sentiment_summary: Dict[str, Any] = Field(..., description="Overall sentiment summary")
    key_topics: List[str] = Field(..., description="Key topics from news")
    articles: List[Dict[str, Any]] = Field(..., description="Analyzed articles")
    impact_assessment: Dict[str, Any] = Field(..., description="Market impact assessment")
    timestamp: datetime = Field(..., description="Analysis timestamp")


class HealthCheckResponse(BaseModel):
    """Response model for health check."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Application version")
    timestamp: datetime = Field(..., description="Health check timestamp")
    components: Dict[str, str] = Field(..., description="Component health status")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    
    error: str = Field(..., description="Error message")
    error_code: Optional[str] = Field(None, description="Error code")
    timestamp: datetime = Field(..., description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request ID for tracking")


class TrainingRequest(BaseModel):
    """Request model for model training."""
    
    retrain_models: bool = Field(True, description="Whether to retrain models")
    run_cross_validation: bool = Field(False, description="Whether to run cross-validation")
    force_data_collection: bool = Field(False, description="Force new data collection")


class TrainingResponse(BaseModel):
    """Response model for training status."""
    
    status: str = Field(..., description="Training status")
    results: Optional[Dict[str, Any]] = Field(None, description="Training results")
    started_at: datetime = Field(..., description="Training start time")
    completed_at: Optional[datetime] = Field(None, description="Training completion time")
    error: Optional[str] = Field(None, description="Error message if failed")