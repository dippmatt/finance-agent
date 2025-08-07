#!/usr/bin/env python3

"""
Quick storage management commands.

Usage:
    python quick_storage.py inspect    # View all storage
    python quick_storage.py clean      # Clean all storage
    python quick_storage.py stats      # Show storage stats
"""

import sys
from pathlib import Path
import sqlite3
import shutil

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finance_agent.core.logger import get_logger
from finance_agent.data.storage import VectorStore

logger = get_logger(__name__)


def show_stats():
    """Show quick storage statistics."""
    print("Finance Agent Storage Stats:")
    print("-" * 40)
    
    # SQLite stats
    sqlite_path = Path("./data/finance_agent.db")
    if sqlite_path.exists():
        size_mb = sqlite_path.stat().st_size / (1024 * 1024)
        
        # Count documents
        try:
            conn = sqlite3.connect(sqlite_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM documents")
            doc_count = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM financial_data")
            fin_count = cursor.fetchone()[0]
            conn.close()
            
            print(f"📄 Documents: {doc_count} items ({size_mb:.2f} MB)")
            print(f"💰 Financial Data: {fin_count} records")
        except Exception:
            print(f"📄 SQLite Database: {size_mb:.2f} MB (could not read contents)")
    else:
        print("📄 Documents: No database found")
    
    # Vector database stats
    vector_path = Path("./data/vector_db")
    if vector_path.exists():
        total_size = sum(f.stat().st_size for f in vector_path.rglob('*') if f.is_file())
        size_mb = total_size / (1024 * 1024)
        
        try:
            vector_store = VectorStore()
            stats = vector_store.get_collection_stats()
            doc_count = stats.get("document_count", 0)
            print(f"🔍 Vector Database: {size_mb:.2f} MB")
            print(f"   Embeddings: {doc_count}")
        except Exception as e:
            file_count = len([f for f in vector_path.rglob('*') if f.is_file()])
            print(f"🔍 Vector Database: {size_mb:.2f} MB ({file_count} files)")
            print(f"   Warning: Could not read collection stats")
    else:
        print("🔍 Vector Database: Not found")


def inspect_storage():
    """Quick inspection of storage contents."""
    print("Finance Agent Storage Contents:")
    print("-" * 40)
    
    # SQLite inspection
    sqlite_path = Path("./data/finance_agent.db")
    if sqlite_path.exists():
        try:
            conn = sqlite3.connect(sqlite_path)
            cursor = conn.cursor()
            
            # Documents
            cursor.execute("SELECT source, COUNT(*) FROM documents GROUP BY source")
            sources = cursor.fetchall()
            print("📄 Documents by source:")
            for source, count in sources:
                print(f"   {source}: {count}")
            
            # Sample titles
            cursor.execute("SELECT title FROM documents WHERE title IS NOT NULL AND title != '' LIMIT 5")
            titles = cursor.fetchall()
            print("\n📖 Sample document titles:")
            for (title,) in titles:
                title_short = title[:60] + "..." if len(title) > 60 else title
                print(f"   • {title_short}")
            
            conn.close()
        except Exception as e:
            print(f"📄 Could not read SQLite database: {e}")
    else:
        print("📄 No SQLite database found")
    
    # Vector database
    vector_path = Path("./data/vector_db")
    if vector_path.exists():
        try:
            vector_store = VectorStore()
            stats = vector_store.get_collection_stats()
            print(f"\n🔍 Vector embeddings: {stats.get('document_count', 0)} documents")
            
            # Sample search
            results = vector_store.search("investment", n_results=3)
            print("🔎 Sample search results for 'investment':")
            for i, result in enumerate(results, 1):
                metadata = result.get("metadata", {})
                title = metadata.get('title', 'No title')[:50]
                print(f"   {i}. {title}...")
                
        except Exception as e:
            print(f"🔍 Could not read vector database: {e}")
    else:
        print("🔍 No vector database found")


def clean_storage():
    """Clean all storage."""
    print("🧹 Cleaning Finance Agent Storage...")
    
    cleaned = False
    
    # Clean SQLite
    sqlite_path = Path("./data/finance_agent.db")
    if sqlite_path.exists():
        sqlite_path.unlink()
        print("✓ Deleted SQLite database")
        cleaned = True
    
    # Clean vector database
    vector_path = Path("./data/vector_db")
    if vector_path.exists():
        shutil.rmtree(vector_path)
        print("✓ Deleted vector database")
        cleaned = True
    
    # Clean other data files (but keep directories for external, processed, raw)
    data_path = Path("./data")
    if data_path.exists():
        for item in data_path.iterdir():
            if item.name not in ["external", "processed", "raw"]:
                if item.is_file():
                    item.unlink()
                    print(f"✓ Deleted {item.name}")
                    cleaned = True
                elif item.is_dir() and item.name != "vector_db":  # vector_db already handled
                    shutil.rmtree(item)
                    print(f"✓ Deleted directory {item.name}")
                    cleaned = True
    
    if not cleaned:
        print("ℹ️  No storage files found to clean")
    else:
        print("🎉 Storage cleanup complete!")


def main():
    if len(sys.argv) != 2:
        print("Usage:")
        print("  python quick_storage.py stats    # Show storage statistics")
        print("  python quick_storage.py inspect  # Inspect storage contents")
        print("  python quick_storage.py clean    # Clean all storage")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "stats":
        show_stats()
    elif command == "inspect":
        inspect_storage()
    elif command == "clean":
        confirm = input("⚠️  This will delete ALL stored data. Continue? (y/N): ").strip().lower()
        if confirm in ['y', 'yes']:
            clean_storage()
        else:
            print("❌ Cancelled.")
    else:
        print(f"❌ Unknown command: {command}")
        print("Available commands: stats, inspect, clean")
        sys.exit(1)


if __name__ == "__main__":
    main()