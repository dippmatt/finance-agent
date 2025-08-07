"""API routes for the Finance Agent application."""

import asyncio
from datetime import datetime
from typing import Any, Dict, List

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import JSONResponse

from ..core.config import get_config
from ..core.exceptions import FinanceAgentError
from ..core.logger import get_logger
from ..data.storage import VectorStore, RelationalStore
from ..models.financial_predictor import FinancialPredictor
from ..models.recommendation_engine import RecommendationEngine
from ..models.training_pipeline import TrainingPipeline
from .models import (
    ErrorResponse,
    FinancialAdviceRequest,
    FinancialAdviceResponse,
    HealthCheckResponse,
    MarketAnalysisRequest,
    MarketAnalysisResponse,
    NewsAnalysisRequest,
    NewsAnalysisResponse,
    PredictionRequest,
    PredictionResponse,
    RecommendationRequest,
    RecommendationResponse,
    TrainingRequest,
    TrainingResponse,
)

logger = get_logger(__name__)
router = APIRouter()

# Global components (would be better managed with dependency injection)
config = get_config()
vector_store = VectorStore()
relational_store = RelationalStore()
financial_predictor = FinancialPredictor()
recommendation_engine = RecommendationEngine(vector_store, relational_store)
training_pipeline = TrainingPipeline()


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check component health
        components = {
            "vector_store": "healthy",
            "relational_store": "healthy",
            "financial_predictor": "healthy",
            "recommendation_engine": "healthy"
        }
        
        # Basic vector store check
        try:
            vector_store.get_collection_stats()
        except Exception as e:
            components["vector_store"] = f"unhealthy: {str(e)}"
        
        # Check if we have any data
        try:
            docs = relational_store.query_documents(limit=1)
            if not docs:
                components["relational_store"] = "healthy but no data"
        except Exception as e:
            components["relational_store"] = f"unhealthy: {str(e)}"
        
        return HealthCheckResponse(
            status="healthy",
            version=config.app.version,
            timestamp=datetime.now(),
            components=components
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/advice", response_model=FinancialAdviceResponse)
async def get_financial_advice(request: FinancialAdviceRequest):
    """Get comprehensive financial advice."""
    try:
        logger.info(f"Generating financial advice for symbols: {request.symbols}")
        
        # Search for relevant information
        search_query = f"investment advice {' '.join(request.symbols)} {request.risk_tolerance} risk"
        relevant_docs = vector_store.search(search_query, n_results=20)
        
        # Get recommendations
        recommendations = recommendation_engine.get_recommendations(
            user_id=1,  # Default user
            user_profile={
                "risk_tolerance": request.risk_tolerance,
                "investment_horizon": request.investment_horizon,
                "preferences": request.preferences or {}
            },
            n_recommendations=10
        )
        
        # Generate advice based on retrieved information
        advice_text = _generate_advice_text(
            symbols=request.symbols,
            relevant_docs=relevant_docs,
            recommendations=recommendations,
            risk_tolerance=request.risk_tolerance,
            investment_amount=request.investment_amount
        )
        
        # Assess risk
        risk_assessment = _assess_portfolio_risk(request.symbols, request.risk_tolerance)
        
        # Market outlook
        market_outlook = _generate_market_outlook(relevant_docs)
        
        # Calculate confidence score
        confidence_score = _calculate_confidence_score(relevant_docs, recommendations)
        
        return FinancialAdviceResponse(
            advice=advice_text,
            recommendations=recommendations,
            risk_assessment=risk_assessment,
            market_outlook=market_outlook,
            confidence_score=confidence_score,
            timestamp=datetime.now()
        )
        
    except FinanceAgentError as e:
        logger.error(f"Finance agent error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in financial advice: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/predict", response_model=PredictionResponse)
async def predict_price(request: PredictionRequest):
    """Predict future price for a financial instrument."""
    try:
        logger.info(f"Predicting price for {request.symbol}")
        
        # Get historical data for the symbol
        financial_data = relational_store.get_financial_data(request.symbol)
        
        if financial_data.empty:
            raise HTTPException(
                status_code=404, 
                detail=f"No historical data found for symbol {request.symbol}"
            )
        
        # Get current price
        current_price = financial_data["Close"].iloc[-1] if not financial_data.empty else 0
        
        # Get text embeddings if sentiment analysis is requested
        text_embeddings = None
        if request.include_sentiment:
            # Search for recent news about the symbol
            news_docs = vector_store.search(f"{request.symbol} news", n_results=10)
            if news_docs:
                # Use the first relevant document's embedding
                text_embeddings = [vector_store.embed_text(news_docs[0]["document"])]
        
        # Make prediction (simplified - would use trained model)
        try:
            predictions = financial_predictor.predict(
                financial_data=financial_data,
                text_embeddings=text_embeddings
            )
            
            if len(predictions) > 0:
                predicted_change = predictions[-1]  # Last prediction
                predicted_price = current_price * (1 + predicted_change)
            else:
                # Fallback prediction
                predicted_change = 0.01  # 1% increase
                predicted_price = current_price * 1.01
                
        except Exception as e:
            logger.warning(f"Prediction model failed, using fallback: {e}")
            # Simple fallback prediction based on recent trend
            if len(financial_data) >= 5:
                recent_change = (financial_data["Close"].iloc[-1] / financial_data["Close"].iloc[-5] - 1)
                predicted_change = recent_change * 0.5  # Conservative estimate
                predicted_price = current_price * (1 + predicted_change)
            else:
                predicted_change = 0.01
                predicted_price = current_price * 1.01
        
        # Calculate price change
        price_change = predicted_price - current_price
        price_change_percent = (price_change / current_price) * 100
        
        # Generate factors influencing the prediction
        factors = _get_prediction_factors(request.symbol, financial_data, text_embeddings)
        
        # Calculate confidence (simplified)
        confidence_score = min(0.8, max(0.3, 0.7 - abs(predicted_change) * 10))
        
        return PredictionResponse(
            symbol=request.symbol,
            current_price=float(current_price),
            predicted_price=float(predicted_price),
            price_change=float(price_change),
            price_change_percent=float(price_change_percent),
            confidence_score=float(confidence_score),
            factors=factors,
            timestamp=datetime.now()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.post("/recommendations", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """Get personalized investment recommendations."""
    try:
        logger.info(f"Getting recommendations for user {request.user_id}")
        
        recommendations = recommendation_engine.get_recommendations(
            user_id=request.user_id or 1,
            user_profile=request.user_profile,
            n_recommendations=request.n_recommendations
        )
        
        return RecommendationResponse(
            recommendations=recommendations,
            total_count=len(recommendations),
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Recommendation error: {e}")
        raise HTTPException(status_code=500, detail="Failed to get recommendations")


@router.post("/market-analysis", response_model=MarketAnalysisResponse)
async def analyze_market(request: MarketAnalysisRequest):
    """Analyze current market conditions."""
    try:
        logger.info("Performing market analysis")
        
        # Search for recent market news and analysis
        market_docs = vector_store.search("market analysis trends outlook", n_results=50)
        
        # Analyze overall sentiment
        overall_sentiment = _analyze_market_sentiment(market_docs)
        
        # Identify market trends
        market_trends = _identify_market_trends(market_docs)
        
        # Sector analysis
        sector_analysis = _analyze_sectors(request.sectors)
        
        # Key events
        key_events = _extract_key_events(market_docs)
        
        # Risk factors and opportunities
        risk_factors = _identify_risk_factors(market_docs)
        opportunities = _identify_opportunities(market_docs)
        
        return MarketAnalysisResponse(
            overall_sentiment=overall_sentiment,
            market_trends=market_trends,
            sector_analysis=sector_analysis,
            key_events=key_events,
            risk_factors=risk_factors,
            opportunities=opportunities,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Market analysis error: {e}")
        raise HTTPException(status_code=500, detail="Market analysis failed")


@router.post("/news-analysis", response_model=NewsAnalysisResponse)
async def analyze_news(request: NewsAnalysisRequest):
    """Analyze recent financial news."""
    try:
        logger.info("Analyzing financial news")
        
        # Build search query
        search_terms = []
        if request.symbols:
            search_terms.extend(request.symbols)
        if request.keywords:
            search_terms.extend(request.keywords)
        
        search_query = " ".join(search_terms) if search_terms else "financial news"
        
        # Search for relevant news
        news_docs = vector_store.search(
            search_query, 
            n_results=request.max_articles,
            filter_metadata={"data_type": "news_article"}
        )
        
        # Analyze sentiment
        sentiment_summary = _analyze_news_sentiment(news_docs)
        
        # Extract key topics
        key_topics = _extract_key_topics(news_docs)
        
        # Assess market impact
        impact_assessment = _assess_news_impact(news_docs)
        
        # Format articles
        articles = []
        for doc in news_docs[:20]:  # Limit to top 20 for response
            article = {
                "title": doc["metadata"].get("title", ""),
                "url": doc["metadata"].get("url", ""),
                "source": doc["metadata"].get("source", ""),
                "trustworthiness_score": doc["metadata"].get("trustworthiness_score", 0.5),
                "sentiment": sentiment_summary.get("average_sentiment", 0),
                "relevance_score": 1 - doc["distance"]
            }
            articles.append(article)
        
        return NewsAnalysisResponse(
            sentiment_summary=sentiment_summary,
            key_topics=key_topics,
            articles=articles,
            impact_assessment=impact_assessment,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"News analysis error: {e}")
        raise HTTPException(status_code=500, detail="News analysis failed")


@router.post("/train", response_model=TrainingResponse)
async def start_training(request: TrainingRequest, background_tasks: BackgroundTasks):
    """Start model training."""
    try:
        logger.info("Starting model training")
        
        # Start training in background
        background_tasks.add_task(
            _run_training_pipeline,
            request.retrain_models,
            request.run_cross_validation,
            request.force_data_collection
        )
        
        return TrainingResponse(
            status="started",
            started_at=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Training start error: {e}")
        raise HTTPException(status_code=500, detail="Failed to start training")


# Helper functions

def _generate_advice_text(symbols: List[str], 
                         relevant_docs: List[Dict[str, Any]], 
                         recommendations: List[Dict[str, Any]],
                         risk_tolerance: str,
                         investment_amount: float) -> str:
    """Generate financial advice text."""
    advice_parts = [
        f"Based on your investment of ${investment_amount:,.2f} and {risk_tolerance} risk tolerance, here's my analysis:",
        "",
        f"For the symbols {', '.join(symbols)}:",
    ]
    
    # Add insights from relevant documents
    if relevant_docs:
        high_quality_docs = [doc for doc in relevant_docs[:5] if doc.get("metadata", {}).get("trustworthiness_score", 0) > 0.7]
        if high_quality_docs:
            advice_parts.append("Key market insights:")
            for doc in high_quality_docs[:3]:
                title = doc.get("metadata", {}).get("title", "Market insight")
                advice_parts.append(f"• {title}")
    
    # Add recommendations
    if recommendations:
        advice_parts.extend([
            "",
            "Top recommendations:",
        ])
        for rec in recommendations[:3]:
            advice_parts.append(f"• Investment option {rec.get('item_id', 'N/A')} (Score: {rec.get('score', 0):.2f})")
    
    return "\n".join(advice_parts)


def _assess_portfolio_risk(symbols: List[str], risk_tolerance: str) -> Dict[str, Any]:
    """Assess portfolio risk."""
    return {
        "risk_level": risk_tolerance,
        "diversification_score": min(len(symbols) * 0.2, 1.0),
        "volatility_estimate": "medium",
        "risk_factors": [
            "Market volatility",
            "Economic uncertainty",
            "Sector concentration" if len(set(symbols)) < 3 else None
        ]
    }


def _generate_market_outlook(relevant_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate market outlook."""
    return {
        "short_term": "neutral",
        "medium_term": "positive",
        "long_term": "positive",
        "key_drivers": [
            "Economic indicators",
            "Corporate earnings",
            "Monetary policy"
        ]
    }


def _calculate_confidence_score(relevant_docs: List[Dict[str, Any]], 
                              recommendations: List[Dict[str, Any]]) -> float:
    """Calculate confidence score for advice."""
    base_confidence = 0.6
    
    # Boost confidence with high-quality sources
    if relevant_docs:
        avg_trustworthiness = sum(
            doc.get("metadata", {}).get("trustworthiness_score", 0.5) 
            for doc in relevant_docs[:10]
        ) / min(len(relevant_docs), 10)
        base_confidence += (avg_trustworthiness - 0.5) * 0.3
    
    # Boost confidence with recommendations
    if recommendations:
        base_confidence += 0.1
    
    return min(base_confidence, 0.95)


def _get_prediction_factors(symbol: str, 
                          financial_data: Any, 
                          text_embeddings: Any) -> List[Dict[str, Any]]:
    """Get factors influencing the prediction."""
    factors = [
        {
            "factor": "Historical price trend",
            "impact": "medium",
            "description": "Recent price movements and patterns"
        },
        {
            "factor": "Market volatility",
            "impact": "high",
            "description": "Current market volatility levels"
        }
    ]
    
    if text_embeddings:
        factors.append({
            "factor": "News sentiment",
            "impact": "medium",
            "description": "Recent news sentiment analysis"
        })
    
    return factors


def _analyze_market_sentiment(market_docs: List[Dict[str, Any]]) -> str:
    """Analyze overall market sentiment."""
    if not market_docs:
        return "neutral"
    
    # Simplified sentiment analysis
    positive_words = ["bullish", "growth", "positive", "rally", "surge"]
    negative_words = ["bearish", "decline", "crash", "fall", "negative"]
    
    positive_count = 0
    negative_count = 0
    
    for doc in market_docs[:20]:
        content = doc.get("document", "").lower()
        positive_count += sum(word in content for word in positive_words)
        negative_count += sum(word in content for word in negative_words)
    
    if positive_count > negative_count * 1.2:
        return "positive"
    elif negative_count > positive_count * 1.2:
        return "negative"
    else:
        return "neutral"


def _identify_market_trends(market_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Identify current market trends."""
    return [
        {
            "trend": "Technology sector strength",
            "confidence": 0.8,
            "timeframe": "short-term"
        },
        {
            "trend": "Interest rate sensitivity",
            "confidence": 0.7,
            "timeframe": "medium-term"
        }
    ]


def _analyze_sectors(sectors: List[str]) -> Dict[str, Any]:
    """Analyze specific sectors."""
    return {
        "technology": {"outlook": "positive", "risk": "medium"},
        "healthcare": {"outlook": "stable", "risk": "low"},
        "finance": {"outlook": "neutral", "risk": "medium"}
    }


def _extract_key_events(market_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract key market events."""
    return [
        {
            "event": "Federal Reserve meeting",
            "impact": "high",
            "date": "upcoming"
        },
        {
            "event": "Earnings season",
            "impact": "medium",
            "date": "current"
        }
    ]


def _identify_risk_factors(market_docs: List[Dict[str, Any]]) -> List[str]:
    """Identify current risk factors."""
    return [
        "Inflation concerns",
        "Geopolitical tensions",
        "Supply chain disruptions"
    ]


def _identify_opportunities(market_docs: List[Dict[str, Any]]) -> List[str]:
    """Identify current opportunities."""
    return [
        "Undervalued growth stocks",
        "Dividend-paying stocks",
        "ESG investments"
    ]


def _analyze_news_sentiment(news_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze sentiment of news articles."""
    if not news_docs:
        return {"average_sentiment": 0, "sentiment_distribution": {"positive": 0, "neutral": 0, "negative": 0}}
    
    sentiments = []
    for doc in news_docs:
        # Use trustworthiness score as a proxy for sentiment
        sentiment = doc.get("metadata", {}).get("trustworthiness_score", 0.5)
        sentiments.append((sentiment - 0.5) * 2)  # Convert to -1 to 1 scale
    
    avg_sentiment = sum(sentiments) / len(sentiments)
    
    # Categorize sentiments
    positive = sum(1 for s in sentiments if s > 0.1)
    negative = sum(1 for s in sentiments if s < -0.1)
    neutral = len(sentiments) - positive - negative
    
    return {
        "average_sentiment": avg_sentiment,
        "sentiment_distribution": {
            "positive": positive,
            "neutral": neutral,
            "negative": negative
        }
    }


def _extract_key_topics(news_docs: List[Dict[str, Any]]) -> List[str]:
    """Extract key topics from news."""
    # Simplified topic extraction
    common_topics = [
        "Market volatility",
        "Interest rates",
        "Corporate earnings",
        "Economic indicators",
        "Technology sector"
    ]
    
    return common_topics[:5]


def _assess_news_impact(news_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Assess the market impact of news."""
    return {
        "overall_impact": "medium",
        "short_term_impact": "low",
        "long_term_impact": "medium",
        "sectors_affected": ["technology", "finance"],
        "confidence": 0.7
    }


async def _run_training_pipeline(retrain_models: bool, 
                               run_cross_validation: bool,
                               force_data_collection: bool):
    """Run the training pipeline in background."""
    try:
        results = await training_pipeline.run_full_pipeline(
            retrain_models=retrain_models,
            run_cross_validation=run_cross_validation
        )
        logger.info(f"Training pipeline completed: {results}")
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")


@router.exception_handler(FinanceAgentError)
async def finance_agent_exception_handler(request, exc: FinanceAgentError):
    """Handle FinanceAgentError exceptions."""
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error=exc.message,
            error_code=exc.error_code,
            timestamp=datetime.now()
        ).dict()
    )