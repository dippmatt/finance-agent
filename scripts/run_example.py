#!/usr/bin/env python3
"""
Example script demonstrating the Finance Agent capabilities.

This script shows how to:
1. Collect and process financial data
2. Train ML models
3. Generate predictions and recommendations
4. Run the API server
"""

import asyncio
import sys
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finance_agent.core.config import get_config
from finance_agent.core.logger import get_logger
from finance_agent.data.collectors import WebIntelligenceOrchestrator
from finance_agent.data.processors import TextProcessor, FinancialDataProcessor
from finance_agent.data.storage import VectorStore, RelationalStore
from finance_agent.models.training_pipeline import TrainingPipeline

logger = get_logger(__name__)


async def run_data_collection_example():
    """Example of data collection and processing."""
    logger.info("=== Data Collection Example ===")
    
    # Initialize orchestrator
    orchestrator = WebIntelligenceOrchestrator()
    
    # Collect data from all sources
    logger.info("Collecting data from all sources...")
    collected_data = await orchestrator.collect_all(
        financial_symbols=["AAPL", "GOOGL", "MSFT"],
        max_news=20,
        max_expert=10,
        max_social=15
    )
    
    logger.info(f"Collected {len(collected_data['financial'])} financial records")
    logger.info(f"Collected {len(collected_data['news'])} news articles")
    logger.info(f"Collected {len(collected_data['expert_opinions'])} expert opinions")
    logger.info(f"Collected {len(collected_data['social_sentiment'])} social posts")
    
    return collected_data


async def run_processing_example(collected_data):
    """Example of data processing."""
    logger.info("=== Data Processing Example ===")
    
    # Initialize processors
    text_processor = TextProcessor()
    financial_processor = FinancialDataProcessor()
    
    # Process text documents
    processed_texts = []
    all_texts = (
        collected_data['news'] + 
        collected_data['expert_opinions'] + 
        collected_data['social_sentiment']
    )
    
    for doc in all_texts[:5]:  # Process first 5 for example
        try:
            processed_doc = text_processor.process_document(doc)
            processed_texts.append(processed_doc)
            logger.info(f"Processed: {processed_doc.get('title', 'Untitled')[:50]}...")
        except Exception as e:
            logger.warning(f"Failed to process document: {e}")
    
    # Process financial data
    processed_financial = []
    for financial_record in collected_data['financial']:
        try:
            processed_fin = financial_processor.process_financial_data(financial_record)
            processed_financial.append(processed_fin)
            logger.info(f"Processed financial data for {financial_record.get('symbol', 'Unknown')}")
        except Exception as e:
            logger.warning(f"Failed to process financial data: {e}")
    
    return {
        'processed_texts': processed_texts,
        'processed_financial': processed_financial
    }


async def run_storage_example(processed_data):
    """Example of data storage."""
    logger.info("=== Data Storage Example ===")
    
    # Initialize storage
    vector_store = VectorStore()
    relational_store = RelationalStore()
    
    # Store text documents
    if processed_data['processed_texts']:
        logger.info("Storing text documents in vector database...")
        vector_store.add_documents(processed_data['processed_texts'])
        
        logger.info("Storing document metadata in relational database...")
        relational_store.save_document_metadata(processed_data['processed_texts'])
    
    # Store financial data
    if processed_data['processed_financial']:
        logger.info("Storing financial data in relational database...")
        relational_store.save_financial_data(processed_data['processed_financial'])
    
    # Test vector search
    logger.info("Testing vector search...")
    search_results = vector_store.search("investment advice technology stocks", n_results=3)
    
    for i, result in enumerate(search_results, 1):
        logger.info(f"Search result {i}: {result['metadata'].get('title', 'No title')[:50]}...")
    
    # Get collection stats
    stats = vector_store.get_collection_stats()
    logger.info(f"Vector store stats: {stats}")


async def run_training_example():
    """Example of model training."""
    logger.info("=== Model Training Example ===")
    
    # Initialize training pipeline
    training_pipeline = TrainingPipeline()
    
    try:
        # Run a simplified training pipeline
        logger.info("Starting training pipeline (this may take a while)...")
        results = await training_pipeline.run_full_pipeline(
            retrain_models=True,
            run_cross_validation=False  # Skip CV for faster example
        )
        
        logger.info("Training completed successfully!")
        logger.info(f"Results: {results}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.info("This is expected if you don't have sufficient training data yet.")


def run_api_example():
    """Example of running the API server."""
    logger.info("=== API Server Example ===")
    
    import uvicorn
    from finance_agent.api.main import app
    from finance_agent.core.config import get_config
    
    config = get_config()
    
    logger.info(f"Starting API server on {config.api.host}:{config.api.port}")
    logger.info("Visit http://localhost:8000/docs for the interactive API documentation")
    logger.info("Press Ctrl+C to stop the server")
    
    try:
        uvicorn.run(
            app,
            host=config.api.host,
            port=config.api.port,
            reload=False,  # Disable reload for example
            log_level="info"
        )
    except KeyboardInterrupt:
        logger.info("API server stopped")


async def run_prediction_example():
    """Example of making predictions."""
    logger.info("=== Prediction Example ===")
    
    # This would normally use trained models
    # For the example, we'll just demonstrate the structure
    
    from finance_agent.models.financial_predictor import FinancialPredictor
    from finance_agent.data.storage import RelationalStore
    
    try:
        predictor = FinancialPredictor()
        relational_store = RelationalStore()
        
        # Try to get some financial data
        symbols = ["AAPL", "GOOGL", "MSFT"]
        
        for symbol in symbols:
            try:
                financial_data = relational_store.get_financial_data(symbol)
                
                if not financial_data.empty:
                    logger.info(f"Found {len(financial_data)} data points for {symbol}")
                    # In a real scenario, you would make predictions here
                    logger.info(f"Would make predictions for {symbol} using trained model")
                else:
                    logger.info(f"No historical data found for {symbol}")
                    
            except Exception as e:
                logger.warning(f"Could not process {symbol}: {e}")
                
    except Exception as e:
        logger.error(f"Prediction example failed: {e}")


async def main():
    """Run all examples."""
    logger.info("Starting Finance Agent Examples")
    logger.info("=" * 50)
    
    try:
        # Step 1: Data Collection
        collected_data = await run_data_collection_example()
        
        # Step 2: Data Processing
        processed_data = await run_processing_example(collected_data)
        
        # Step 3: Data Storage
        await run_storage_example(processed_data)
        
        # Step 4: Prediction Example
        await run_prediction_example()
        
        # Step 5: Training Example (optional, can be slow)
        user_input = input("\nDo you want to run the training example? (y/N): ").strip().lower()
        if user_input == 'y':
            await run_training_example()
        else:
            logger.info("Skipping training example")
        
        # Step 6: API Server Example
        user_input = input("\nDo you want to start the API server? (y/N): ").strip().lower()
        if user_input == 'y':
            run_api_example()
        else:
            logger.info("Skipping API server example")
        
        logger.info("All examples completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Examples interrupted by user")
    except Exception as e:
        logger.error("Example failed: %s", str(e), exc_info=True)


if __name__ == "__main__":
    # Run the examples
    asyncio.run(main())