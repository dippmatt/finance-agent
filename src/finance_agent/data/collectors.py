"""Data collection modules for financial data and web intelligence."""

import asyncio
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse

import aiohttp
import feedparser
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from newspaper import Article
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from ..core.config import get_config
from ..core.exceptions import DataSourceError, WebScrapingError
from ..core.logger import get_logger

logger = get_logger(__name__)


class BaseCollector(ABC):
    """Base class for all data collectors."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or {}
        self.app_config = get_config()
        
    @abstractmethod
    async def collect(self, **kwargs) -> List[Dict[str, Any]]:
        """Collect data from the source."""
        pass
    
    def _add_metadata(self, data: Dict[str, Any], source: str) -> Dict[str, Any]:
        """Add metadata to collected data."""
        data.update({
            "collected_at": datetime.now().isoformat(),
            "source": source,
            "collector": self.__class__.__name__,
        })
        return data


class FinancialDataCollector(BaseCollector):
    """Collector for financial market data."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.symbols = self.app_config.data_sources.financial.get("symbols", [])
        
    async def collect(self, symbols: Optional[List[str]] = None, period: str = "1y") -> List[Dict[str, Any]]:
        """Collect financial data for specified symbols."""
        symbols = symbols or self.symbols
        collected_data = []
        
        for symbol in symbols:
            try:
                logger.info(f"Collecting financial data for {symbol}")
                
                # Get basic info
                ticker = yf.Ticker(symbol)
                info = ticker.info
                
                # Get historical data
                hist_data = ticker.history(period=period)
                
                # Get news
                news = ticker.news
                
                # Prepare data
                data = {
                    "symbol": symbol,
                    "info": info,
                    "historical_data": hist_data.to_dict("records"),
                    "news": news,
                    "data_type": "financial",
                }
                
                collected_data.append(self._add_metadata(data, f"yfinance_{symbol}"))
                
            except Exception as e:
                logger.error(f"Failed to collect data for {symbol}: {e}")
                raise DataSourceError(f"Failed to collect financial data for {symbol}", source="yfinance")
        
        return collected_data
    
    async def collect_real_time(self, symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Collect real-time financial data."""
        symbols = symbols or self.symbols
        collected_data = []
        
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                
                # Get current price and other real-time data
                data = {
                    "symbol": symbol,
                    "current_price": ticker.info.get("regularMarketPrice"),
                    "previous_close": ticker.info.get("regularMarketPreviousClose"),
                    "volume": ticker.info.get("regularMarketVolume"),
                    "market_cap": ticker.info.get("marketCap"),
                    "pe_ratio": ticker.info.get("trailingPE"),
                    "data_type": "real_time_financial",
                }
                
                collected_data.append(self._add_metadata(data, f"yfinance_realtime_{symbol}"))
                
            except Exception as e:
                logger.error(f"Failed to collect real-time data for {symbol}: {e}")
                
        return collected_data


class NewsCollector(BaseCollector):
    """Collector for financial news from various sources."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.sources = self.app_config.data_sources.web_intelligence.get("sources", {}).get("news", [])
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": self.app_config.data_sources.web_intelligence.get("scraping", {}).get(
                "user_agent", "Mozilla/5.0 (compatible; FinanceAgent/1.0)"
            )
        })
    
    async def collect(self, max_articles: int = 100) -> List[Dict[str, Any]]:
        """Collect news articles from configured sources."""
        collected_data = []
        
        for source in self.sources:
            try:
                logger.info(f"Collecting news from {source['url']}")
                
                if source["url"].endswith(".rss") or "rss" in source["url"]:
                    articles = await self._collect_from_rss(source, max_articles)
                else:
                    articles = await self._collect_from_website(source, max_articles)
                
                collected_data.extend(articles)
                
                # Rate limiting
                await asyncio.sleep(1)
                
            except Exception as e:
                logger.error(f"Failed to collect from {source['url']}: {e}")
                
        return collected_data[:max_articles]
    
    async def _collect_from_rss(self, source: Dict[str, Any], max_articles: int) -> List[Dict[str, Any]]:
        """Collect articles from RSS feed."""
        try:
            feed = feedparser.parse(source["url"])
            articles = []
            
            for entry in feed.entries[:max_articles]:
                try:
                    # Get full article content
                    article = Article(entry.link)
                    article.download()
                    article.parse()
                    
                    data = {
                        "title": entry.title,
                        "url": entry.link,
                        "content": article.text,
                        "summary": entry.get("summary", ""),
                        "published_date": entry.get("published"),
                        "author": entry.get("author", ""),
                        "category": source.get("category", "general"),
                        "trustworthiness": source.get("trustworthiness", 0.5),
                        "data_type": "news_article",
                    }
                    
                    articles.append(self._add_metadata(data, source["url"]))
                    
                except Exception as e:
                    logger.warning(f"Failed to process article {entry.link}: {e}")
                    continue
            
            return articles
            
        except Exception as e:
            raise WebScrapingError(f"Failed to collect from RSS feed: {e}", url=source["url"])
    
    async def _collect_from_website(self, source: Dict[str, Any], max_articles: int) -> List[Dict[str, Any]]:
        """Collect articles from website using web scraping."""
        try:
            response = self.session.get(source["url"], timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, "html.parser")
            articles = []
            
            # Generic article extraction - can be customized per source
            article_links = soup.find_all("a", href=True)
            article_urls = set()
            
            for link in article_links:
                href = link.get("href")
                if href and ("article" in href.lower() or "news" in href.lower()):
                    full_url = urljoin(source["url"], href)
                    article_urls.add(full_url)
            
            for url in list(article_urls)[:max_articles]:
                try:
                    article = Article(url)
                    article.download()
                    article.parse()
                    
                    if len(article.text) > 100:  # Filter out very short articles
                        data = {
                            "title": article.title,
                            "url": url,
                            "content": article.text,
                            "summary": article.summary,
                            "published_date": article.publish_date.isoformat() if article.publish_date else None,
                            "author": ", ".join(article.authors) if article.authors else "",
                            "category": source.get("category", "general"),
                            "trustworthiness": source.get("trustworthiness", 0.5),
                            "data_type": "news_article",
                        }
                        
                        articles.append(self._add_metadata(data, source["url"]))
                
                except Exception as e:
                    logger.warning(f"Failed to process article {url}: {e}")
                    continue
            
            return articles
            
        except Exception as e:
            raise WebScrapingError(f"Failed to collect from website: {e}", url=source["url"])


class ExpertOpinionCollector(BaseCollector):
    """Collector for expert opinions from newsletters, blogs, and analysis."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.sources = self.app_config.data_sources.web_intelligence.get("sources", {}).get("expert_opinions", {})
        
    async def collect(self, max_articles: int = 50) -> List[Dict[str, Any]]:
        """Collect expert opinions from configured sources."""
        collected_data = []
        
        # Collect from Substack feeds
        if "substack" in self.sources:
            for feed_url in self.sources["substack"]:
                try:
                    logger.info(f"Collecting from Substack: {feed_url}")
                    articles = await self._collect_from_substack(feed_url, max_articles // len(self.sources["substack"]))
                    collected_data.extend(articles)
                except Exception as e:
                    logger.error(f"Failed to collect from {feed_url}: {e}")
        
        return collected_data
    
    async def _collect_from_substack(self, feed_url: str, max_articles: int) -> List[Dict[str, Any]]:
        """Collect articles from Substack RSS feed."""
        try:
            feed = feedparser.parse(feed_url)
            articles = []
            
            for entry in feed.entries[:max_articles]:
                try:
                    # Extract author from feed
                    author = feed.feed.get("title", "").split(" by ")[-1] if " by " in feed.feed.get("title", "") else ""
                    
                    data = {
                        "title": entry.title,
                        "url": entry.link,
                        "content": BeautifulSoup(entry.get("content", [{}])[0].get("value", ""), "html.parser").get_text(),
                        "summary": entry.get("summary", ""),
                        "published_date": entry.get("published"),
                        "author": author,
                        "source_type": "expert_opinion",
                        "platform": "substack",
                        "trustworthiness": 0.8,  # Generally high for expert newsletters
                        "data_type": "expert_opinion",
                    }
                    
                    articles.append(self._add_metadata(data, feed_url))
                    
                except Exception as e:
                    logger.warning(f"Failed to process Substack article {entry.link}: {e}")
                    continue
            
            return articles
            
        except Exception as e:
            raise WebScrapingError(f"Failed to collect from Substack: {e}", url=feed_url)


class SocialSentimentCollector(BaseCollector):
    """Collector for social media sentiment and discussions."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        self.sources = self.app_config.data_sources.web_intelligence.get("sources", {}).get("social_sentiment", {})
        
    async def collect(self, max_posts: int = 100) -> List[Dict[str, Any]]:
        """Collect social sentiment data."""
        collected_data = []
        
        # Collect from Reddit
        if "reddit" in self.sources:
            for subreddit in self.sources["reddit"]:
                try:
                    logger.info(f"Collecting from Reddit: {subreddit}")
                    posts = await self._collect_from_reddit(subreddit, max_posts // len(self.sources["reddit"]))
                    collected_data.extend(posts)
                except Exception as e:
                    logger.error(f"Failed to collect from {subreddit}: {e}")
        
        return collected_data
    
    async def _collect_from_reddit(self, subreddit: str, max_posts: int) -> List[Dict[str, Any]]:
        """Collect posts from Reddit using web scraping."""
        try:
            # Use old Reddit for easier scraping
            url = f"https://old.reddit.com/{subreddit}/hot/.json?limit={max_posts}"
            
            headers = {
                "User-Agent": "FinanceAgent/1.0 (by /u/financeagent)"
            }
            
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            
            data = response.json()
            posts = []
            
            for post_data in data["data"]["children"]:
                post = post_data["data"]
                
                # Filter for financial relevance
                if any(keyword in post.get("title", "").lower() for keyword in 
                       ["stock", "invest", "trade", "market", "etf", "fund", "portfolio"]):
                    
                    data_item = {
                        "title": post.get("title"),
                        "content": post.get("selftext", ""),
                        "url": f"https://reddit.com{post.get('permalink')}",
                        "score": post.get("score", 0),
                        "num_comments": post.get("num_comments", 0),
                        "created_date": datetime.fromtimestamp(post.get("created_utc", 0)).isoformat(),
                        "author": post.get("author", ""),
                        "subreddit": subreddit,
                        "platform": "reddit",
                        "trustworthiness": 0.4,  # Lower for social media
                        "data_type": "social_sentiment",
                    }
                    
                    posts.append(self._add_metadata(data_item, f"reddit_{subreddit}"))
            
            return posts
            
        except Exception as e:
            raise WebScrapingError(f"Failed to collect from Reddit: {e}", url=f"reddit.com/{subreddit}")


class WebIntelligenceOrchestrator:
    """Orchestrates all web intelligence collection."""
    
    def __init__(self) -> None:
        self.financial_collector = FinancialDataCollector()
        self.news_collector = NewsCollector()
        self.expert_collector = ExpertOpinionCollector()
        self.social_collector = SocialSentimentCollector()
        
    async def collect_all(self, 
                         financial_symbols: Optional[List[str]] = None,
                         max_news: int = 100,
                         max_expert: int = 50,
                         max_social: int = 100) -> Dict[str, List[Dict[str, Any]]]:
        """Collect data from all sources."""
        logger.info("Starting comprehensive data collection")
        
        # Run all collectors concurrently
        tasks = [
            self.financial_collector.collect(financial_symbols),
            self.news_collector.collect(max_news),
            self.expert_collector.collect(max_expert),
            self.social_collector.collect(max_social),
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return {
            "financial": results[0] if not isinstance(results[0], Exception) else [],
            "news": results[1] if not isinstance(results[1], Exception) else [],
            "expert_opinions": results[2] if not isinstance(results[2], Exception) else [],
            "social_sentiment": results[3] if not isinstance(results[3], Exception) else [],
        }