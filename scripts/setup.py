#!/usr/bin/env python3
"""
Setup script for Finance Agent.

This script helps with initial setup and configuration.
"""

import os
import shutil
import sys
from pathlib import Path


def create_directories():
    """Create necessary directories."""
    directories = [
        "data/raw",
        "data/processed", 
        "data/external",
        "data/vector_db",
        "logs",
        "mlruns",
        "models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")


def setup_environment():
    """Setup environment file."""
    env_example = Path("env.example")
    env_file = Path(".env")
    
    if env_example.exists() and not env_file.exists():
        shutil.copy(env_example, env_file)
        print("✓ Created .env file from env.example")
        print("  Please edit .env with your configuration")
    elif env_file.exists():
        print("✓ .env file already exists")
    else:
        print("⚠ env.example not found")


def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        "torch",
        "transformers", 
        "fastapi",
        "chromadb",
        "yfinance",
        "pandas",
        "numpy",
        "scikit-learn"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"✗ {package} - NOT INSTALLED")
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All required packages are installed")
    return True


def test_configuration():
    """Test basic configuration."""
    try:
        sys.path.insert(0, "src")
        from finance_agent.core.config import get_config
        
        config = get_config()
        print("✓ Configuration loaded successfully")
        print(f"  App: {config.app.name} v{config.app.version}")
        print(f"  Environment: {config.app.environment}")
        
        return True
        
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False


def main():
    """Main setup function."""
    print("Finance Agent Setup")
    print("=" * 50)
    
    # Change to project root directory
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    os.chdir(project_root)
    
    print(f"Project root: {project_root}")
    print()
    
    # Setup steps
    print("1. Creating directories...")
    create_directories()
    print()
    
    print("2. Setting up environment...")
    setup_environment()
    print()
    
    print("3. Checking dependencies...")
    deps_ok = check_dependencies()
    print()
    
    if not deps_ok:
        print("❌ Setup incomplete - install missing dependencies first")
        sys.exit(1)
    
    print("4. Testing configuration...")
    config_ok = test_configuration()
    print()
    
    if config_ok:
        print("✅ Setup completed successfully!")
        print()
        print("Next steps:")
        print("1. Edit .env file with your settings")
        print("2. Run: python scripts/run_example.py")
        print("3. Or start the API: python -m uvicorn src.finance_agent.api.main:app --reload")
    else:
        print("❌ Setup completed with warnings")
        print("Please check the configuration and try again")


if __name__ == "__main__":
    main()