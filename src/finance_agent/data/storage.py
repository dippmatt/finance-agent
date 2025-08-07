"""Storage systems for vector and relational data."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
import pandas as pd
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from ..core.config import get_config
from ..core.exceptions import DatabaseError, EmbeddingError
from ..core.logger import get_logger

logger = get_logger(__name__)

Base = declarative_base()


class DocumentRecord(Base):
    """SQLAlchemy model for document metadata."""
    
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True)
    document_id = Column(String, unique=True, nullable=False)
    title = Column(String)
    url = Column(String)
    source = Column(String)
    data_type = Column(String)
    author = Column(String)
    published_date = Column(DateTime)
    collected_at = Column(DateTime)
    trustworthiness_score = Column(Float)
    recency_score = Column(Float)
    quality_score = Column(Float)
    sentiment_polarity = Column(Float)
    sentiment_subjectivity = Column(Float)
    word_count = Column(Integer)
    metadata_json = Column(Text)  # Store additional metadata as JSON


class FinancialDataRecord(Base):
    """SQLAlchemy model for financial data."""
    
    __tablename__ = "financial_data"
    
    id = Column(Integer, primary_key=True)
    symbol = Column(String, nullable=False)
    date = Column(DateTime, nullable=False)
    open_price = Column(Float)
    high_price = Column(Float)
    low_price = Column(Float)
    close_price = Column(Float)
    volume = Column(Integer)
    market_cap = Column(Float)
    pe_ratio = Column(Float)
    data_json = Column(Text)  # Store additional data as JSON


class VectorStore:
    """Vector database for storing and retrieving document embeddings."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or get_config().database.vector_db
        self.collection_name = self.config.get("collection_name", "financial_intelligence")
        self.persist_directory = Path(self.config.get("persist_directory", "./data/vector_db"))
        
        # Initialize embedding model
        model_name = self.config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        self.embedding_model = SentenceTransformer(model_name)
        
        # Initialize ChromaDB
        self._initialize_chromadb()
        
    def _initialize_chromadb(self) -> None:
        """Initialize ChromaDB client and collection."""
        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            
            # Create ChromaDB client
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            logger.info(f"Initialized ChromaDB collection: {self.collection_name}")
            
        except Exception as e:
            raise DatabaseError(f"Failed to initialize ChromaDB: {e}", operation="initialization")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text."""
        try:
            if not text or not text.strip():
                raise EmbeddingError("Empty text provided for embedding")
            
            embedding = self.embedding_model.encode(text, normalize_embeddings=True)
            return embedding.tolist()
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embedding: {e}")
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple documents."""
        try:
            if not documents:
                return []
            
            # Filter out empty documents
            valid_docs = [doc for doc in documents if doc and doc.strip()]
            if not valid_docs:
                raise EmbeddingError("No valid documents provided for embedding")
            
            embeddings = self.embedding_model.encode(valid_docs, normalize_embeddings=True)
            return embeddings.tolist()
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents to the vector store."""
        try:
            if not documents:
                logger.warning("No documents provided to add")
                return
            
            # Prepare data for ChromaDB
            ids = []
            texts = []
            metadatas = []
            
            for doc in documents:
                # Generate unique ID - handle empty strings properly
                doc_id = doc.get("document_id")
                if not doc_id or doc_id.strip() == "":
                    # Generate ID from URL and title hash
                    url = doc.get('url', '')
                    title = doc.get('title', '')
                    source = doc.get('source', 'unknown')
                    doc_id = f"{source}_{abs(hash(url + title))}"
                ids.append(str(doc_id))
                
                # Combine title and content for embedding
                title = doc.get("title", "")
                content = doc.get("processed_content") or doc.get("content", "")
                text = f"{title} {content}".strip()
                texts.append(text)
                
                # Prepare metadata
                metadata = {
                    "title": title,
                    "url": doc.get("url", ""),
                    "source": doc.get("source", ""),
                    "data_type": doc.get("data_type", ""),
                    "author": doc.get("author", ""),
                    "trustworthiness_score": doc.get("trustworthiness_score", 0.5),
                    "recency_score": doc.get("recency_score", 0.5),
                    "quality_score": doc.get("quality_score", 0.5),
                    "collected_at": doc.get("collected_at", ""),
                }
                metadatas.append(metadata)
            
            # Generate embeddings
            embeddings = self.embed_documents(texts)
            
            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=texts
            )
            
            logger.info(f"Added {len(documents)} documents to vector store")
            
        except Exception as e:
            raise DatabaseError(f"Failed to add documents to vector store: {e}", operation="add_documents")
    
    def search(self, 
               query: str, 
               n_results: int = 10,
               filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        try:
            if not query or not query.strip():
                raise ValueError("Empty query provided")
            
            # Generate query embedding
            query_embedding = self.embed_text(query)
            
            # Search in collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = []
            if results["documents"]:
                for i, doc in enumerate(results["documents"][0]):
                    result = {
                        "document": doc,
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i],
                        "id": results["ids"][0][i],
                    }
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            raise DatabaseError(f"Failed to search vector store: {e}", operation="search")
    
    def get_similar_documents(self, 
                            document_id: str, 
                            n_results: int = 10) -> List[Dict[str, Any]]:
        """Find documents similar to a given document."""
        try:
            # Get the document
            result = self.collection.get(ids=[document_id])
            if not result["documents"]:
                raise ValueError(f"Document {document_id} not found")
            
            # Use the document text as query
            document_text = result["documents"][0]
            return self.search(document_text, n_results + 1)[1:]  # Exclude the document itself
            
        except Exception as e:
            raise DatabaseError(f"Failed to find similar documents: {e}", operation="similarity_search")
    
    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from the vector store."""
        try:
            self.collection.delete(ids=document_ids)
            logger.info(f"Deleted {len(document_ids)} documents from vector store")
            
        except Exception as e:
            raise DatabaseError(f"Failed to delete documents: {e}", operation="delete_documents")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        try:
            count = self.collection.count()
            return {
                "document_count": count,
                "collection_name": self.collection_name,
                "embedding_model": self.config.get("embedding_model"),
            }
            
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {}


class RelationalStore:
    """Relational database for structured data storage."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or get_config().database.relational_db
        self.database_url = self.config.get("url", "sqlite:///./data/finance_agent.db")
        
        # Initialize database
        self._initialize_database()
        
    def _initialize_database(self) -> None:
        """Initialize database connection and tables."""
        try:
            self.engine = create_engine(
                self.database_url,
                echo=self.config.get("echo", False)
            )
            
            # Create tables
            Base.metadata.create_all(self.engine)
            
            # Create session factory
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            
            logger.info("Initialized relational database")
            
        except Exception as e:
            raise DatabaseError(f"Failed to initialize database: {e}", operation="initialization")
    
    def get_session(self):
        """Get database session."""
        return self.SessionLocal()
    
    def save_document_metadata(self, documents: List[Dict[str, Any]]) -> None:
        """Save document metadata to relational database."""
        try:
            session = self.get_session()
            
            for doc in documents:
                doc_data = self._prepare_document_data(doc)
                
                # Check if document already exists
                existing = session.query(DocumentRecord).filter_by(
                    document_id=doc_data["document_id"]
                ).first()
                
                if existing:
                    # Update existing record
                    for key, value in doc_data.items():
                        if hasattr(existing, key):
                            setattr(existing, key, value)
                else:
                    # Create new record
                    record = DocumentRecord(**doc_data)
                    session.add(record)
            
            session.commit()
            logger.info(f"Saved metadata for {len(documents)} documents")
            
        except Exception as e:
            session.rollback()
            raise DatabaseError(f"Failed to save document metadata: {e}", operation="save_metadata")
        finally:
            session.close()
    
    def _prepare_document_data(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare document data for database storage."""
        # Parse published date
        published_date = None
        if doc.get("published_date"):
            try:
                if isinstance(doc["published_date"], str):
                    published_date = datetime.fromisoformat(doc["published_date"].replace("Z", "+00:00"))
                else:
                    published_date = doc["published_date"]
            except:
                pass
        
        # Parse collected_at
        collected_at = None
        if doc.get("collected_at"):
            try:
                collected_at = datetime.fromisoformat(doc["collected_at"])
            except:
                pass
        
        # Prepare additional metadata as JSON
        metadata = {
            key: value for key, value in doc.items()
            if key not in ["document_id", "title", "url", "source", "data_type", "author", 
                          "published_date", "collected_at", "trustworthiness_score", 
                          "recency_score", "quality_score", "sentiment", "word_count"]
        }
        
        sentiment = doc.get("sentiment", {})
        
        # Generate document_id if missing or empty
        doc_id = doc.get("document_id")
        if not doc_id or doc_id.strip() == "":
            url = doc.get('url', '')
            title = doc.get('title', '')
            source = doc.get('source', 'unknown')
            doc_id = f"{source}_{abs(hash(url + title))}"
        
        return {
            "document_id": doc_id,
            "title": doc.get("title", "")[:500],  # Limit length
            "url": doc.get("url", "")[:1000],
            "source": doc.get("source", "")[:200],
            "data_type": doc.get("data_type", "")[:100],
            "author": doc.get("author", "")[:200],
            "published_date": published_date,
            "collected_at": collected_at,
            "trustworthiness_score": doc.get("trustworthiness_score"),
            "recency_score": doc.get("recency_score"),
            "quality_score": doc.get("quality_score"),
            "sentiment_polarity": sentiment.get("polarity"),
            "sentiment_subjectivity": sentiment.get("subjectivity"),
            "word_count": doc.get("word_count"),
            "metadata_json": json.dumps(metadata, default=str),
        }
    
    def save_financial_data(self, financial_data: List[Dict[str, Any]]) -> None:
        """Save financial data to database."""
        try:
            session = self.get_session()
            
            for data in financial_data:
                symbol = data.get("symbol")
                historical_data = data.get("historical_data", [])
                
                for record in historical_data:
                    # Check if record already exists
                    date = pd.to_datetime(record.get("Date")).to_pydatetime() if record.get("Date") else None
                    
                    if date:
                        existing = session.query(FinancialDataRecord).filter_by(
                            symbol=symbol, date=date
                        ).first()
                        
                        if not existing:
                            financial_record = FinancialDataRecord(
                                symbol=symbol,
                                date=date,
                                open_price=record.get("Open"),
                                high_price=record.get("High"),
                                low_price=record.get("Low"),
                                close_price=record.get("Close"),
                                volume=record.get("Volume"),
                                data_json=json.dumps(record, default=str)
                            )
                            session.add(financial_record)
            
            session.commit()
            logger.info(f"Saved financial data for {len(financial_data)} symbols")
            
        except Exception as e:
            session.rollback()
            raise DatabaseError(f"Failed to save financial data: {e}", operation="save_financial_data")
        finally:
            session.close()
    
    def query_documents(self, 
                       filters: Optional[Dict[str, Any]] = None,
                       limit: int = 100) -> List[Dict[str, Any]]:
        """Query documents from database."""
        try:
            session = self.get_session()
            query = session.query(DocumentRecord)
            
            # Apply filters
            if filters:
                if "data_type" in filters:
                    query = query.filter(DocumentRecord.data_type == filters["data_type"])
                if "source" in filters:
                    query = query.filter(DocumentRecord.source.contains(filters["source"]))
                if "min_quality_score" in filters:
                    query = query.filter(DocumentRecord.quality_score >= filters["min_quality_score"])
            
            # Apply limit
            query = query.limit(limit)
            
            # Execute query and convert to dict
            results = []
            for record in query.all():
                result = {
                    "document_id": record.document_id,
                    "title": record.title,
                    "url": record.url,
                    "source": record.source,
                    "data_type": record.data_type,
                    "author": record.author,
                    "published_date": record.published_date.isoformat() if record.published_date else None,
                    "trustworthiness_score": record.trustworthiness_score,
                    "recency_score": record.recency_score,
                    "quality_score": record.quality_score,
                    "sentiment_polarity": record.sentiment_polarity,
                    "sentiment_subjectivity": record.sentiment_subjectivity,
                    "word_count": record.word_count,
                }
                
                # Add metadata
                if record.metadata_json:
                    try:
                        metadata = json.loads(record.metadata_json)
                        result.update(metadata)
                    except:
                        pass
                
                results.append(result)
            
            return results
            
        except Exception as e:
            raise DatabaseError(f"Failed to query documents: {e}", operation="query_documents")
        finally:
            session.close()
    
    def get_financial_data(self, 
                          symbol: str,
                          start_date: Optional[datetime] = None,
                          end_date: Optional[datetime] = None) -> pd.DataFrame:
        """Get financial data as DataFrame."""
        try:
            session = self.get_session()
            query = session.query(FinancialDataRecord).filter_by(symbol=symbol)
            
            if start_date:
                query = query.filter(FinancialDataRecord.date >= start_date)
            if end_date:
                query = query.filter(FinancialDataRecord.date <= end_date)
            
            query = query.order_by(FinancialDataRecord.date)
            
            # Convert to DataFrame
            data = []
            for record in query.all():
                row = {
                    "Date": record.date,
                    "Open": record.open_price,
                    "High": record.high_price,
                    "Low": record.low_price,
                    "Close": record.close_price,
                    "Volume": record.volume,
                }
                data.append(row)
            
            return pd.DataFrame(data)
            
        except Exception as e:
            raise DatabaseError(f"Failed to get financial data: {e}", operation="get_financial_data")
        finally:
            session.close()