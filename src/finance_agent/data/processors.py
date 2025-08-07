"""Data processing modules for text and financial data."""

import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob

from ..core.config import get_config
from ..core.exceptions import ValidationError
from ..core.logger import get_logger

logger = get_logger(__name__)


class TextProcessor:
    """Advanced text processing for financial content."""
    
    def __init__(self) -> None:
        self.config = get_config()
        self.financial_keywords = {
            "bullish": ["bull", "bullish", "buy", "long", "positive", "growth", "rally", "surge"],
            "bearish": ["bear", "bearish", "sell", "short", "negative", "decline", "crash", "drop"],
            "neutral": ["hold", "neutral", "stable", "sideways", "consolidate"],
        }
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if not text:
            return ""
        
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", "", text)
        
        # Remove URLs
        text = re.sub(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+", "", text)
        
        # Remove special characters but keep financial symbols
        text = re.sub(r"[^\w\s$%.]", " ", text)
        
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        
        return text.strip()
    
    def extract_financial_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract financial entities like stock symbols, companies, etc."""
        entities = {
            "stock_symbols": [],
            "companies": [],
            "financial_terms": [],
            "numbers": [],
        }
        
        # Extract stock symbols (e.g., $AAPL, TSLA)
        stock_pattern = r"\$?[A-Z]{1,5}(?:\.[A-Z]{1,2})?"
        entities["stock_symbols"] = list(set(re.findall(stock_pattern, text.upper())))
        
        # Extract financial numbers (prices, percentages, etc.)
        number_pattern = r"\$?[\d,]+\.?\d*%?"
        entities["numbers"] = re.findall(number_pattern, text)
        
        # Extract common financial terms
        financial_terms = [
            "earnings", "revenue", "profit", "loss", "dividend", "yield", "pe ratio",
            "market cap", "volume", "volatility", "beta", "rsi", "macd", "ema", "sma"
        ]
        
        for term in financial_terms:
            if term.lower() in text.lower():
                entities["financial_terms"].append(term)
        
        return entities
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment with financial context."""
        blob = TextBlob(text)
        
        # Base sentiment
        base_sentiment = blob.sentiment
        
        # Financial sentiment analysis
        text_lower = text.lower()
        bullish_score = sum(1 for word in self.financial_keywords["bullish"] if word in text_lower)
        bearish_score = sum(1 for word in self.financial_keywords["bearish"] if word in text_lower)
        neutral_score = sum(1 for word in self.financial_keywords["neutral"] if word in text_lower)
        
        total_financial = bullish_score + bearish_score + neutral_score
        
        if total_financial > 0:
            financial_sentiment = (bullish_score - bearish_score) / total_financial
        else:
            financial_sentiment = 0.0
        
        # Combine base and financial sentiment
        combined_sentiment = (base_sentiment.polarity + financial_sentiment) / 2
        
        return {
            "polarity": combined_sentiment,
            "subjectivity": base_sentiment.subjectivity,
            "financial_sentiment": financial_sentiment,
            "bullish_signals": bullish_score,
            "bearish_signals": bearish_score,
            "neutral_signals": neutral_score,
        }
    
    def extract_key_phrases(self, text: str, max_phrases: int = 10) -> List[str]:
        """Extract key phrases using TF-IDF."""
        try:
            # Use TF-IDF to find important phrases
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 3),
                max_features=max_phrases * 2,
                stop_words="english"
            )
            
            tfidf_matrix = vectorizer.fit_transform([text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]
            
            # Get top phrases
            top_indices = scores.argsort()[-max_phrases:][::-1]
            key_phrases = [feature_names[i] for i in top_indices if scores[i] > 0]
            
            return key_phrases
            
        except Exception as e:
            logger.warning(f"Failed to extract key phrases: {e}")
            return []
    
    def process_document(self, document: Dict[str, Any]) -> Dict[str, Any]:
        """Process a complete document with all text analysis."""
        content = document.get("content", "")
        title = document.get("title", "")
        
        if not content and not title:
            raise ValidationError("Document must have content or title")
        
        # Combine title and content for analysis
        full_text = f"{title} {content}".strip()
        
        # Clean text
        cleaned_text = self.clean_text(full_text)
        
        # Extract features
        entities = self.extract_financial_entities(cleaned_text)
        sentiment = self.analyze_sentiment(cleaned_text)
        key_phrases = self.extract_key_phrases(cleaned_text)
        
        # Calculate text statistics
        word_count = len(cleaned_text.split())
        char_count = len(cleaned_text)
        
        processed_document = {
            **document,
            "processed_content": cleaned_text,
            "word_count": word_count,
            "char_count": char_count,
            "entities": entities,
            "sentiment": sentiment,
            "key_phrases": key_phrases,
            "processing_timestamp": datetime.now().isoformat(),
        }
        
        return processed_document


class FinancialDataProcessor:
    """Processor for financial market data."""
    
    def __init__(self) -> None:
        self.config = get_config()
        
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators for financial data."""
        if df.empty:
            return df
        
        # Ensure we have the required columns
        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logger.warning(f"Missing columns for technical indicators: {missing_columns}")
            return df
        
        df = df.copy()
        
        # Moving averages
        df["SMA_20"] = df["Close"].rolling(window=20).mean()
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        df["EMA_12"] = df["Close"].ewm(span=12).mean()
        df["EMA_26"] = df["Close"].ewm(span=26).mean()
        
        # MACD
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
        
        # RSI
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df["BB_Middle"] = df["Close"].rolling(window=20).mean()
        bb_std = df["Close"].rolling(window=20).std()
        df["BB_Upper"] = df["BB_Middle"] + (bb_std * 2)
        df["BB_Lower"] = df["BB_Middle"] - (bb_std * 2)
        
        # Volatility
        df["Volatility"] = df["Close"].pct_change().rolling(window=20).std()
        
        # Volume indicators
        df["Volume_SMA"] = df["Volume"].rolling(window=20).mean()
        df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA"]
        
        return df
    
    def calculate_returns(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        """Calculate returns for different periods."""
        if periods is None:
            periods = [1, 5, 10, 20, 50]
        
        df = df.copy()
        
        for period in periods:
            df[f"Return_{period}d"] = df["Close"].pct_change(periods=period)
            df[f"Log_Return_{period}d"] = np.log(df["Close"] / df["Close"].shift(period))
        
        return df
    
    def process_financial_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process financial data with technical analysis."""
        try:
            historical_data = data.get("historical_data", [])
            if not historical_data:
                return data
            
            # Convert to DataFrame
            df = pd.DataFrame(historical_data)
            
            # Calculate technical indicators
            df = self.calculate_technical_indicators(df)
            
            # Calculate returns
            df = self.calculate_returns(df)
            
            # Add processed data back
            processed_data = {
                **data,
                "technical_indicators": df.to_dict("records"),
                "processing_timestamp": datetime.now().isoformat(),
            }
            
            return processed_data
            
        except Exception as e:
            logger.error(f"Failed to process financial data: {e}")
            return data


class TrustworthinessScorer:
    """Scorer for evaluating trustworthiness of information sources."""
    
    def __init__(self) -> None:
        self.config = get_config()
        self.model = None
        self.scaler = StandardScaler()
        self._initialize_model()
        
    def _initialize_model(self) -> None:
        """Initialize the trustworthiness scoring model."""
        # For now, use a simple rule-based system
        # In production, this would be trained on labeled data
        self.domain_scores = {
            "bloomberg.com": 0.95,
            "reuters.com": 0.90,
            "wsj.com": 0.90,
            "ft.com": 0.85,
            "yahoo.com": 0.70,
            "cnbc.com": 0.75,
            "marketwatch.com": 0.70,
            "reddit.com": 0.40,
            "twitter.com": 0.35,
            "substack.com": 0.65,
        }
        
    def extract_features(self, document: Dict[str, Any]) -> np.ndarray:
        """Extract features for trustworthiness scoring."""
        features = []
        
        # Source domain score
        url = document.get("url", "")
        domain = self._extract_domain(url)
        domain_score = self.domain_scores.get(domain, 0.5)
        features.append(domain_score)
        
        # Author reputation (simplified)
        author = document.get("author", "")
        author_score = 0.7 if author else 0.3
        features.append(author_score)
        
        # Content quality indicators
        content = document.get("content", "")
        word_count = len(content.split()) if content else 0
        
        # Length score (longer articles tend to be more researched)
        length_score = min(word_count / 1000, 1.0)
        features.append(length_score)
        
        # Sentiment extremity (extreme sentiment might indicate bias)
        sentiment = document.get("sentiment", {})
        sentiment_extremity = abs(sentiment.get("polarity", 0))
        features.append(1 - sentiment_extremity)  # Less extreme = more trustworthy
        
        # Recency score
        published_date = document.get("published_date")
        recency_score = self._calculate_recency_score(published_date)
        features.append(recency_score)
        
        # Citation/reference indicators
        citation_score = self._calculate_citation_score(content)
        features.append(citation_score)
        
        return np.array(features)
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return parsed.netloc.lower().replace("www.", "")
        except:
            return ""
    
    def _calculate_recency_score(self, published_date: str) -> float:
        """Calculate recency score (newer is better for financial news)."""
        if not published_date:
            return 0.3
        
        try:
            if isinstance(published_date, str):
                pub_date = datetime.fromisoformat(published_date.replace("Z", "+00:00"))
            else:
                pub_date = published_date
            
            days_ago = (datetime.now() - pub_date.replace(tzinfo=None)).days
            
            # Exponential decay - news loses relevance quickly
            recency_score = np.exp(-days_ago / 7)  # Half-life of 1 week
            return min(recency_score, 1.0)
            
        except Exception as e:
            logger.warning(f"Failed to parse date {published_date}: {e}")
            return 0.3
    
    def _calculate_citation_score(self, content: str) -> float:
        """Calculate score based on citations and references."""
        if not content:
            return 0.0
        
        # Look for indicators of well-researched content
        citation_indicators = [
            r"according to",
            r"research shows",
            r"study found",
            r"data from",
            r"reported by",
            r"analysis by",
        ]
        
        citation_count = sum(len(re.findall(pattern, content.lower())) for pattern in citation_indicators)
        return min(citation_count * 0.1, 1.0)
    
    def score_trustworthiness(self, document: Dict[str, Any]) -> float:
        """Score the trustworthiness of a document."""
        try:
            features = self.extract_features(document)
            
            # Simple weighted average for now
            weights = np.array([0.3, 0.15, 0.1, 0.15, 0.2, 0.1])  # Domain, author, length, sentiment, recency, citations
            
            if len(features) != len(weights):
                logger.warning(f"Feature length mismatch: {len(features)} vs {len(weights)}")
                return 0.5
            
            score = np.average(features, weights=weights)
            return float(np.clip(score, 0.0, 1.0))
            
        except Exception as e:
            logger.error(f"Failed to score trustworthiness: {e}")
            return 0.5
    
    def score_recency(self, document: Dict[str, Any]) -> float:
        """Score the recency of a document."""
        published_date = document.get("published_date")
        return self._calculate_recency_score(published_date)
    
    def process_document_scoring(self, document: Dict[str, Any]) -> Dict[str, Any]:
        """Add trustworthiness and recency scores to document."""
        trustworthiness_score = self.score_trustworthiness(document)
        recency_score = self.score_recency(document)
        
        # Combined quality score
        quality_score = (trustworthiness_score * 0.7) + (recency_score * 0.3)
        
        scored_document = {
            **document,
            "trustworthiness_score": trustworthiness_score,
            "recency_score": recency_score,
            "quality_score": quality_score,
            "scoring_timestamp": datetime.now().isoformat(),
        }
        
        return scored_document