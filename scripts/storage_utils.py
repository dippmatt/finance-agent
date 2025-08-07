#!/usr/bin/env python3

"""
Utility script for inspecting and managing Finance Agent data storage.

This script allows you to:
1. View stored data
2. Clean/reset storage
3. Get storage statistics
"""

import asyncio
import sys
from pathlib import Path
import sqlite3
import shutil
from typing import Dict, Any

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finance_agent.core.config import get_config
from finance_agent.core.logger import get_logger
from finance_agent.data.storage import VectorStore, RelationalStore

logger = get_logger(__name__)


def inspect_sqlite_database():
    """Inspect the SQLite database contents."""
    logger.info("=== SQLite Database Inspection ===")
    
    config = get_config()
    # Default database path
    db_path = Path("./data/finance_agent.db")
    
    if not db_path.exists():
        logger.info("No SQLite database found at ./data/finance_agent.db")
        return
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get table info
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        logger.info(f"Found {len(tables)} tables:")
        
        for (table_name,) in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            logger.info(f"  - {table_name}: {count} records")
            
            if count > 0 and count <= 5:
                # Show sample data for small tables
                cursor.execute(f"SELECT * FROM {table_name} LIMIT 3")
                rows = cursor.fetchall()
                
                # Get column names
                cursor.execute(f"PRAGMA table_info({table_name})")
                columns = [col[1] for col in cursor.fetchall()]
                
                logger.info(f"    Sample data from {table_name}:")
                for row in rows:
                    row_data = dict(zip(columns, row))
                    # Truncate long values
                    for key, value in row_data.items():
                        if isinstance(value, str) and len(value) > 50:
                            row_data[key] = value[:47] + "..."
                    logger.info(f"      {row_data}")
        
        conn.close()
        
    except Exception as e:
        logger.error(f"Error inspecting SQLite database: {e}")


def inspect_vector_database():
    """Inspect the ChromaDB vector database."""
    logger.info("=== Vector Database Inspection ===")
    
    try:
        vector_store = VectorStore()
        stats = vector_store.get_collection_stats()
        
        logger.info(f"Vector database stats: {stats}")
        
        if stats.get("document_count", 0) > 0:
            # Try a sample search
            logger.info("Performing sample search for 'investment'...")
            results = vector_store.search("investment", n_results=3)
            
            logger.info(f"Found {len(results)} results:")
            for i, result in enumerate(results, 1):
                metadata = result.get("metadata", {})
                logger.info(f"  {i}. Title: {metadata.get('title', 'No title')[:50]}...")
                logger.info(f"     Source: {metadata.get('source', 'Unknown')}")
                logger.info(f"     Score: {result.get('distance', 'N/A')}")
                
    except Exception as e:
        logger.error(f"Error inspecting vector database: {e}")
        logger.info("Vector database directory exists but may be corrupted or incompatible")


def clean_all_storage():
    """Clean all storage (SQLite and vector database)."""
    logger.info("=== Cleaning All Storage ===")
    
    # Clean SQLite database
    sqlite_path = Path("./data/finance_agent.db")
    if sqlite_path.exists():
        sqlite_path.unlink()
        logger.info("✓ Deleted SQLite database")
    else:
        logger.info("- No SQLite database to delete")
    
    # Clean vector database
    vector_path = Path("./data/vector_db")
    if vector_path.exists():
        shutil.rmtree(vector_path)
        logger.info("✓ Deleted vector database directory")
    else:
        logger.info("- No vector database directory to delete")
    
    # Clean any other data files
    data_path = Path("./data")
    if data_path.exists():
        for item in data_path.iterdir():
            if item.name not in ["external", "processed", "raw", "vector_db"] and item.name != "finance_agent.db":
                if item.is_file():
                    item.unlink()
                    logger.info(f"✓ Deleted {item}")
                elif item.is_dir():
                    shutil.rmtree(item)
                    logger.info(f"✓ Deleted directory {item}")
    
    logger.info("🧹 Storage cleanup complete!")


def get_storage_stats():
    """Get storage statistics."""
    logger.info("=== Storage Statistics ===")
    
    # SQLite stats
    sqlite_path = Path("./data/finance_agent.db")
    if sqlite_path.exists():
        size_mb = sqlite_path.stat().st_size / (1024 * 1024)
        logger.info(f"SQLite Database: {size_mb:.2f} MB")
        
        try:
            conn = sqlite3.connect(sqlite_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            
            total_records = 0
            for (table_name,) in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                count = cursor.fetchone()[0]
                total_records += count
                logger.info(f"  - {table_name}: {count} records")
            
            logger.info(f"  Total records: {total_records}")
            conn.close()
            
        except Exception as e:
            logger.error(f"Could not read SQLite contents: {e}")
    else:
        logger.info("SQLite Database: Not found")
    
    # Vector database stats
    vector_path = Path("./data/vector_db")
    if vector_path.exists():
        # Calculate directory size
        total_size = sum(f.stat().st_size for f in vector_path.rglob('*') if f.is_file())
        size_mb = total_size / (1024 * 1024)
        
        try:
            vector_store = VectorStore()
            stats = vector_store.get_collection_stats()
            doc_count = stats.get("document_count", 0)
            logger.info(f"Vector Database: {size_mb:.2f} MB")
            logger.info(f"  - Embeddings: {doc_count}")
        except Exception as e:
            file_count = len([f for f in vector_path.rglob('*') if f.is_file()])
            logger.info(f"Vector Database: {size_mb:.2f} MB ({file_count} files)")
            logger.info(f"  - Could not read collection stats: {e}")
    else:
        logger.info("Vector Database: Not found")


def interactive_menu():
    """Interactive menu for storage management."""
    while True:
        print("\n" + "="*50)
        print("Finance Agent Storage Management")
        print("="*50)
        print("1. 📊 View storage statistics")
        print("2. 🔍 Inspect SQLite database")
        print("3. 🔍 Inspect vector database")
        print("4. 🔍 Inspect all storage")
        print("5. 🧹 Clean all storage")
        print("6. 🚪 Exit")
        print("-"*50)
        
        choice = input("Select an option (1-6): ").strip()
        
        if choice == "1":
            get_storage_stats()
        elif choice == "2":
            inspect_sqlite_database()
        elif choice == "3":
            inspect_vector_database()
        elif choice == "4":
            inspect_sqlite_database()
            print()
            inspect_vector_database()
        elif choice == "5":
            confirm = input("⚠️  This will delete ALL stored data. Continue? (y/N): ").strip().lower()
            if confirm in ['y', 'yes']:
                clean_all_storage()
            else:
                print("Cancelled.")
        elif choice == "6":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1-6.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        if command == "stats":
            get_storage_stats()
        elif command == "inspect":
            inspect_sqlite_database()
            print()
            inspect_vector_database()
        elif command == "clean":
            confirm = input("⚠️  This will delete ALL stored data. Continue? (y/N): ").strip().lower()
            if confirm in ['y', 'yes']:
                clean_all_storage()
            else:
                print("Cancelled.")
        else:
            print(f"Unknown command: {command}")
            print("Usage: python storage_utils.py [stats|inspect|clean]")
    else:
        interactive_menu()