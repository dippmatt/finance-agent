"""Training pipeline for financial prediction and recommendation models."""

import asyncio
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from ..core.config import get_config
from ..core.exceptions import ModelError
from ..core.logger import get_logger
from ..data.collectors import WebIntelligenceOrchestrator
from ..data.processors import TextProcessor, FinancialDataProcessor, TrustworthinessScorer
from ..data.storage import VectorStore, RelationalStore
from .financial_predictor import FinancialPredictor
from .recommendation_engine import RecommendationEngine

logger = get_logger(__name__)


class TrainingPipeline:
    """Comprehensive training pipeline for all models."""
    
    def __init__(self) -> None:
        self.config = get_config()
        self.training_config = self.config.training
        
        # Initialize components
        self.data_orchestrator = WebIntelligenceOrchestrator()
        self.text_processor = TextProcessor()
        self.financial_processor = FinancialDataProcessor()
        self.trustworthiness_scorer = TrustworthinessScorer()
        
        # Initialize storage
        self.vector_store = VectorStore()
        self.relational_store = RelationalStore()
        
        # Initialize models
        self.financial_predictor = FinancialPredictor()
        self.recommendation_engine = RecommendationEngine(self.vector_store, self.relational_store)
        
        # MLflow setup
        self._setup_mlflow()
        
    def _setup_mlflow(self) -> None:
        """Setup MLflow for experiment tracking."""
        try:
            mlflow_config = self.config.monitoring.mlflow
            mlflow.set_tracking_uri(mlflow_config.get("tracking_uri", "./mlruns"))
            mlflow.set_experiment(mlflow_config.get("experiment_name", "finance_agent"))
            
            logger.info("MLflow tracking initialized")
            
        except Exception as e:
            logger.warning(f"Failed to setup MLflow: {e}")
    
    async def collect_training_data(self, 
                                  start_date: Optional[str] = None,
                                  end_date: Optional[str] = None) -> Dict[str, Any]:
        """Collect comprehensive training data."""
        try:
            logger.info("Starting training data collection...")
            
            # Set date range
            if not start_date:
                start_date = self.training_config.historical_data.get("start_date", "2020-01-01")
            if not end_date:
                end_date = self.training_config.historical_data.get("end_date", "2024-01-01")
            
            # Collect all data sources
            collected_data = await self.data_orchestrator.collect_all(
                max_news=500,
                max_expert=200,
                max_social=300
            )
            
            logger.info(f"Collected {len(collected_data['financial'])} financial records")
            logger.info(f"Collected {len(collected_data['news'])} news articles")
            logger.info(f"Collected {len(collected_data['expert_opinions'])} expert opinions")
            logger.info(f"Collected {len(collected_data['social_sentiment'])} social posts")
            
            return collected_data
            
        except Exception as e:
            raise ModelError(f"Failed to collect training data: {e}")
    
    def process_training_data(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process and enrich training data."""
        try:
            logger.info("Processing training data...")
            
            processed_data = {
                "financial": [],
                "text_documents": [],
                "embeddings": []
            }
            
            # Process financial data
            for financial_record in raw_data["financial"]:
                processed_financial = self.financial_processor.process_financial_data(financial_record)
                processed_data["financial"].append(processed_financial)
            
            # Process text documents (news, expert opinions, social)
            text_documents = []
            text_documents.extend(raw_data["news"])
            text_documents.extend(raw_data["expert_opinions"])
            text_documents.extend(raw_data["social_sentiment"])
            
            for doc in text_documents:
                # Process text content
                processed_doc = self.text_processor.process_document(doc)
                
                # Score trustworthiness and recency
                scored_doc = self.trustworthiness_scorer.process_document_scoring(processed_doc)
                
                processed_data["text_documents"].append(scored_doc)
            
            logger.info(f"Processed {len(processed_data['financial'])} financial records")
            logger.info(f"Processed {len(processed_data['text_documents'])} text documents")
            
            return processed_data
            
        except Exception as e:
            raise ModelError(f"Failed to process training data: {e}")
    
    def store_training_data(self, processed_data: Dict[str, Any]) -> None:
        """Store processed data in vector and relational databases."""
        try:
            logger.info("Storing training data...")
            
            # Store text documents in vector database
            if processed_data["text_documents"]:
                self.vector_store.add_documents(processed_data["text_documents"])
                self.relational_store.save_document_metadata(processed_data["text_documents"])
            
            # Store financial data in relational database
            if processed_data["financial"]:
                self.relational_store.save_financial_data(processed_data["financial"])
            
            logger.info("Training data stored successfully")
            
        except Exception as e:
            raise ModelError(f"Failed to store training data: {e}")
    
    def prepare_model_data(self, processed_data: Dict[str, Any]) -> Tuple[pd.DataFrame, np.ndarray]:
        """Prepare data for model training."""
        try:
            logger.info("Preparing model training data...")
            
            # Combine financial data
            financial_dfs = []
            for financial_record in processed_data["financial"]:
                if "technical_indicators" in financial_record:
                    df = pd.DataFrame(financial_record["technical_indicators"])
                    df["symbol"] = financial_record["symbol"]
                    financial_dfs.append(df)
            
            if not financial_dfs:
                raise ModelError("No financial data available for training")
            
            combined_financial_df = pd.concat(financial_dfs, ignore_index=True)
            
            # Create text embeddings matrix
            text_embeddings = []
            if processed_data["text_documents"]:
                for doc in processed_data["text_documents"]:
                    content = doc.get("processed_content", "")
                    if content:
                        embedding = self.vector_store.embed_text(content)
                        text_embeddings.append(embedding)
            
            text_embeddings_array = np.array(text_embeddings) if text_embeddings else None
            
            logger.info(f"Prepared financial data: {combined_financial_df.shape}")
            if text_embeddings_array is not None:
                logger.info(f"Prepared text embeddings: {text_embeddings_array.shape}")
            
            return combined_financial_df, text_embeddings_array
            
        except Exception as e:
            raise ModelError(f"Failed to prepare model data: {e}")
    
    def train_financial_predictor(self, 
                                 financial_data: pd.DataFrame,
                                 text_embeddings: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Train the financial prediction model."""
        try:
            logger.info("Training financial predictor...")
            
            with mlflow.start_run(run_name="financial_predictor_training"):
                # Log parameters
                mlflow.log_params({
                    "model_type": "financial_predictor",
                    "architecture": self.config.models.financial_predictor.get("architecture", "transformer"),
                    "data_points": len(financial_data),
                    "features": len(financial_data.columns),
                    "has_text_embeddings": text_embeddings is not None
                })
                
                # Prepare data loaders
                train_loader, val_loader = self.financial_predictor.prepare_data(
                    financial_data=financial_data,
                    text_embeddings=text_embeddings,
                    sequence_length=60,
                    train_split=0.8
                )
                
                # Train model
                architecture = self.config.models.financial_predictor.get("architecture", "transformer")
                self.financial_predictor.train(train_loader, val_loader, architecture)
                
                # Evaluate model
                metrics = self.financial_predictor.evaluate(val_loader)
                
                # Log metrics
                mlflow.log_metrics(metrics)
                
                # Save model
                model_path = self.config.get_project_root() / "models" / "financial_predictor.pth"
                model_path.parent.mkdir(exist_ok=True)
                self.financial_predictor.save_model(str(model_path))
                
                # Log model artifact
                mlflow.log_artifact(str(model_path))
                
                logger.info(f"Financial predictor training completed. Metrics: {metrics}")
                
                return metrics
                
        except Exception as e:
            raise ModelError(f"Failed to train financial predictor: {e}")
    
    def train_recommendation_engine(self) -> Dict[str, Any]:
        """Train the recommendation engine."""
        try:
            logger.info("Training recommendation engine...")
            
            with mlflow.start_run(run_name="recommendation_engine_training"):
                # Train recommenders
                self.recommendation_engine.train_recommenders()
                
                # Evaluate recommendations (simplified)
                evaluation_metrics = {
                    "training_completed": True,
                    "timestamp": datetime.now().isoformat()
                }
                
                # Log metrics
                mlflow.log_metrics({
                    "recommendation_training_success": 1.0
                })
                
                logger.info("Recommendation engine training completed")
                
                return evaluation_metrics
                
        except Exception as e:
            raise ModelError(f"Failed to train recommendation engine: {e}")
    
    def cross_validate_models(self, 
                             financial_data: pd.DataFrame,
                             text_embeddings: Optional[np.ndarray] = None,
                             n_splits: int = 5) -> Dict[str, Any]:
        """Perform cross-validation on models."""
        try:
            logger.info(f"Starting {n_splits}-fold cross-validation...")
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=n_splits)
            
            cv_results = {
                "financial_predictor": {
                    "mse_scores": [],
                    "mae_scores": [],
                    "directional_accuracy_scores": []
                }
            }
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(financial_data)):
                logger.info(f"Cross-validation fold {fold + 1}/{n_splits}")
                
                with mlflow.start_run(run_name=f"cv_fold_{fold + 1}", nested=True):
                    # Split data
                    train_data = financial_data.iloc[train_idx]
                    val_data = financial_data.iloc[val_idx]
                    
                    # Split text embeddings if available
                    train_embeddings = text_embeddings[train_idx] if text_embeddings is not None else None
                    val_embeddings = text_embeddings[val_idx] if text_embeddings is not None else None
                    
                    # Create temporary predictor for this fold
                    fold_predictor = FinancialPredictor()
                    
                    # Prepare data
                    train_loader, val_loader = fold_predictor.prepare_data(
                        financial_data=train_data,
                        text_embeddings=train_embeddings,
                        train_split=1.0  # Use all training data
                    )
                    
                    # Create validation loader
                    val_dataset = fold_predictor.prepare_data(
                        financial_data=val_data,
                        text_embeddings=val_embeddings,
                        train_split=0.0  # Use all as validation
                    )[1]
                    
                    # Train model
                    architecture = self.config.models.financial_predictor.get("architecture", "transformer")
                    fold_predictor.train(train_loader, val_dataset, architecture)
                    
                    # Evaluate
                    metrics = fold_predictor.evaluate(val_dataset)
                    
                    # Store results
                    cv_results["financial_predictor"]["mse_scores"].append(metrics["mse"])
                    cv_results["financial_predictor"]["mae_scores"].append(metrics["mae"])
                    cv_results["financial_predictor"]["directional_accuracy_scores"].append(metrics["directional_accuracy"])
                    
                    # Log fold metrics
                    mlflow.log_metrics({
                        f"fold_{fold + 1}_mse": metrics["mse"],
                        f"fold_{fold + 1}_mae": metrics["mae"],
                        f"fold_{fold + 1}_directional_accuracy": metrics["directional_accuracy"]
                    })
            
            # Calculate average metrics
            avg_metrics = {}
            for model_name, scores in cv_results.items():
                avg_metrics[model_name] = {}
                for metric_name, values in scores.items():
                    avg_metrics[model_name][f"avg_{metric_name}"] = np.mean(values)
                    avg_metrics[model_name][f"std_{metric_name}"] = np.std(values)
            
            logger.info(f"Cross-validation completed. Average metrics: {avg_metrics}")
            
            return avg_metrics
            
        except Exception as e:
            raise ModelError(f"Failed to perform cross-validation: {e}")
    
    async def run_full_pipeline(self, 
                               retrain_models: bool = True,
                               run_cross_validation: bool = False) -> Dict[str, Any]:
        """Run the complete training pipeline."""
        try:
            logger.info("Starting full training pipeline...")
            
            pipeline_start_time = datetime.now()
            
            with mlflow.start_run(run_name="full_training_pipeline"):
                # Step 1: Collect data
                raw_data = await self.collect_training_data()
                
                # Step 2: Process data
                processed_data = self.process_training_data(raw_data)
                
                # Step 3: Store data
                self.store_training_data(processed_data)
                
                # Step 4: Prepare model data
                financial_data, text_embeddings = self.prepare_model_data(processed_data)
                
                results = {
                    "pipeline_start_time": pipeline_start_time.isoformat(),
                    "data_collection": {
                        "financial_records": len(raw_data["financial"]),
                        "news_articles": len(raw_data["news"]),
                        "expert_opinions": len(raw_data["expert_opinions"]),
                        "social_posts": len(raw_data["social_sentiment"])
                    },
                    "data_processing": {
                        "processed_documents": len(processed_data["text_documents"]),
                        "financial_data_points": len(financial_data)
                    }
                }
                
                if retrain_models:
                    # Step 5: Train financial predictor
                    predictor_metrics = self.train_financial_predictor(financial_data, text_embeddings)
                    results["financial_predictor"] = predictor_metrics
                    
                    # Step 6: Train recommendation engine
                    recommendation_metrics = self.train_recommendation_engine()
                    results["recommendation_engine"] = recommendation_metrics
                
                if run_cross_validation:
                    # Step 7: Cross-validation
                    cv_results = self.cross_validate_models(financial_data, text_embeddings)
                    results["cross_validation"] = cv_results
                
                # Pipeline completion
                pipeline_end_time = datetime.now()
                pipeline_duration = (pipeline_end_time - pipeline_start_time).total_seconds()
                
                results.update({
                    "pipeline_end_time": pipeline_end_time.isoformat(),
                    "pipeline_duration_seconds": pipeline_duration,
                    "success": True
                })
                
                # Log overall metrics
                mlflow.log_metrics({
                    "pipeline_duration_minutes": pipeline_duration / 60,
                    "total_data_points": len(financial_data),
                    "pipeline_success": 1.0
                })
                
                logger.info(f"Full training pipeline completed in {pipeline_duration:.2f} seconds")
                
                return results
                
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            
            # Log failure
            try:
                mlflow.log_metrics({"pipeline_success": 0.0})
            except:
                pass
            
            raise ModelError(f"Training pipeline failed: {e}")
    
    def schedule_retraining(self, interval_hours: int = 24) -> None:
        """Schedule periodic model retraining."""
        try:
            logger.info(f"Scheduling model retraining every {interval_hours} hours")
            
            # This would typically be implemented with a scheduler like Airflow
            # For now, just log the intention
            next_training = datetime.now() + timedelta(hours=interval_hours)
            logger.info(f"Next training scheduled for: {next_training}")
            
        except Exception as e:
            logger.error(f"Failed to schedule retraining: {e}")
    
    def evaluate_model_drift(self, financial_data: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate model performance drift over time."""
        try:
            logger.info("Evaluating model drift...")
            
            # This is a simplified drift detection
            # In production, you'd use more sophisticated methods
            
            # Split data into time windows
            data_size = len(financial_data)
            window_size = data_size // 4  # 4 time windows
            
            drift_metrics = {
                "windows": [],
                "performance_trend": None,
                "drift_detected": False
            }
            
            for i in range(4):
                start_idx = i * window_size
                end_idx = min((i + 1) * window_size, data_size)
                window_data = financial_data.iloc[start_idx:end_idx]
                
                # Calculate basic statistics for this window
                window_stats = {
                    "window": i + 1,
                    "start_date": window_data.index[0] if hasattr(window_data.index, 'date') else start_idx,
                    "end_date": window_data.index[-1] if hasattr(window_data.index, 'date') else end_idx,
                    "mean_return": window_data.get("Return_1d", pd.Series()).mean() if "Return_1d" in window_data.columns else 0,
                    "volatility": window_data.get("Volatility", pd.Series()).mean() if "Volatility" in window_data.columns else 0
                }
                
                drift_metrics["windows"].append(window_stats)
            
            # Simple drift detection based on volatility changes
            volatilities = [w["volatility"] for w in drift_metrics["windows"]]
            if len(volatilities) >= 2:
                recent_vol = np.mean(volatilities[-2:])
                historical_vol = np.mean(volatilities[:-2]) if len(volatilities) > 2 else volatilities[0]
                
                if recent_vol > historical_vol * 1.5:  # 50% increase in volatility
                    drift_metrics["drift_detected"] = True
                    drift_metrics["drift_reason"] = "Significant increase in volatility"
            
            logger.info(f"Model drift evaluation completed. Drift detected: {drift_metrics['drift_detected']}")
            
            return drift_metrics
            
        except Exception as e:
            logger.error(f"Failed to evaluate model drift: {e}")
            return {"error": str(e), "drift_detected": False}