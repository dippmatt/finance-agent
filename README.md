# Finance Agent 🚀

A sophisticated ML-based financial advice application that combines historical financial data with real-time web intelligence to provide actionable trading recommendations for stocks and ETFs.

## 🌟 Features

### Core Capabilities
- **Multi-Source Data Intelligence**: Combines financial data, news articles, expert opinions, and social sentiment
- **State-of-the-Art ML Models**: Transformer and LSTM-based prediction models
- **Trustworthiness Scoring**: Advanced scoring system for information sources based on recency and reliability
- **Hybrid Recommendation Engine**: Combines collaborative filtering, content-based, and neural approaches
- **Real-time Web Scraping**: Automated collection from financial news, Substack newsletters, and social media
- **Vector Database Integration**: ChromaDB for semantic search and document retrieval
- **Comprehensive API**: RESTful API with FastAPI for easy integration

### Advanced Features
- **Cross-validation and Model Drift Detection**: Robust model evaluation and monitoring
- **MLflow Integration**: Experiment tracking and model versioning
- **Automated Training Pipeline**: End-to-end training with historical and web data
- **Risk Assessment**: Portfolio risk analysis and recommendations
- **Market Sentiment Analysis**: Real-time sentiment analysis from multiple sources
- **Quality Enhancement**: Information source enrichment and validation

## 🏗️ Architecture

```mermaid
graph TD
    A[Web Sources] --> B[Data Collectors]
    B --> C[Text Processors]
    C --> D[Vector Store]
    D --> E[ML Models]
    E --> F[Recommendation Engine]
    F --> G[API Layer]
    G --> H[Client Applications]
    
    I[Financial Data] --> J[Financial Processors]
    J --> K[Relational Store]
    K --> E
    
    L[Training Pipeline] --> E
    M[MLflow] --> L
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- 8GB+ RAM recommended
- Internet connection for data collection

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd finance-agent
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the example script**:
```bash
python scripts/run_example.py
```

This will:
- Collect sample financial and web data
- Process and store the data
- Demonstrate model training capabilities
- Optionally start the API server

### API Server

Start the API server:
```bash
python -m uvicorn src.finance_agent.api.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API documentation.

## 📊 Usage Examples

### Getting Financial Advice

```python
import asyncio
from finance_agent.api.models import FinancialAdviceRequest
from finance_agent.api.routes import get_financial_advice

# Create request
request = FinancialAdviceRequest(
    symbols=["AAPL", "GOOGL", "SPY"],
    investment_amount=10000.0,
    risk_tolerance="medium",
    investment_horizon="long",
    preferences={"sectors": ["technology", "healthcare"]}
)

# Get advice
advice = await get_financial_advice(request)
print(advice.advice)
```

### Making Price Predictions

```python
from finance_agent.api.models import PredictionRequest

request = PredictionRequest(
    symbol="AAPL",
    prediction_horizon=5,
    include_sentiment=True
)

prediction = await predict_price(request)
print(f"Current: ${prediction.current_price:.2f}")
print(f"Predicted: ${prediction.predicted_price:.2f}")
print(f"Change: {prediction.price_change_percent:.2f}%")
```

### Training Models

```python
from finance_agent.models.training_pipeline import TrainingPipeline

pipeline = TrainingPipeline()
results = await pipeline.run_full_pipeline(
    retrain_models=True,
    run_cross_validation=True
)
```

## 🔧 Configuration

The application uses YAML configuration files. Key settings:

```yaml
# configs/config.yaml
data_sources:
  financial:
    providers: [yfinance, alpha_vantage]
    symbols: ["SPY", "QQQ", "VTI", "AAPL", "GOOGL"]
  
  web_intelligence:
    sources:
      news:
        - url: "https://feeds.bloomberg.com/markets/news.rss"
          trustworthiness: 0.9
      expert_opinions:
        substack:
          - "https://stratechery.com/feed/"

models:
  financial_predictor:
    architecture: "transformer"
    hidden_size: 512
    num_layers: 6
    learning_rate: 0.001
```

## 🧠 ML Models

### Financial Predictor
- **Transformer Architecture**: State-of-the-art attention-based model
- **Multi-modal Input**: Combines price data with text embeddings
- **Technical Indicators**: 15+ technical indicators included
- **Cross-validation**: Time-series aware validation

### Recommendation Engine
- **Hybrid Approach**: Combines multiple recommendation strategies
- **Collaborative Filtering**: User-based recommendations
- **Content-based**: Feature similarity recommendations
- **Neural Recommender**: Deep learning-based recommendations

### Trustworthiness Scorer
- **Source Reliability**: Domain-based scoring
- **Recency Weighting**: Time-decay for information freshness
- **Content Quality**: Citation and reference analysis
- **Bias Detection**: Sentiment extremity analysis

## 📈 Data Sources

### Financial Data
- **Yahoo Finance**: Historical prices and company data
- **Alpha Vantage**: Real-time market data
- **Technical Indicators**: RSI, MACD, Bollinger Bands, etc.

### Web Intelligence
- **News Sources**: Bloomberg, Reuters, Yahoo Finance, CNBC
- **Expert Opinions**: Substack newsletters, financial blogs
- **Social Sentiment**: Reddit discussions (r/investing, r/SecurityAnalysis)

### Quality Enhancement
- **Automatic Filtering**: Remove low-quality content
- **Duplicate Detection**: Prevent redundant information
- **Fact Checking**: Cross-reference multiple sources
- **Bias Correction**: Account for source bias

## 🔍 API Endpoints

### Core Endpoints
- `POST /api/v1/advice` - Get comprehensive financial advice
- `POST /api/v1/predict` - Predict future prices
- `POST /api/v1/recommendations` - Get personalized recommendations
- `POST /api/v1/market-analysis` - Analyze market conditions
- `POST /api/v1/news-analysis` - Analyze recent financial news

### Management Endpoints
- `GET /api/v1/health` - Health check
- `POST /api/v1/train` - Start model training
- `GET /docs` - Interactive API documentation

## 🛠️ Development

### Project Structure
```
finance-agent/
├── src/finance_agent/
│   ├── core/           # Configuration and utilities
│   ├── data/           # Data collection and processing
│   ├── models/         # ML models and training
│   ├── api/            # FastAPI application
│   └── utils/          # Helper utilities
├── configs/            # Configuration files
├── scripts/            # Utility scripts
├── tests/              # Test suite
└── data/               # Data storage
```

### Running Tests
```bash
pytest tests/ -v
```

### Code Quality
```bash
# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

## 📊 Monitoring and Evaluation

### MLflow Integration
- Experiment tracking
- Model versioning
- Performance metrics
- Parameter logging

### Model Monitoring
- Performance drift detection
- Data quality monitoring
- Automated retraining triggers
- A/B testing capabilities

### Metrics Tracked
- **Prediction Accuracy**: MSE, MAE, directional accuracy
- **Recommendation Quality**: Precision, recall, diversity
- **System Performance**: Latency, throughput, error rates
- **Data Quality**: Freshness, completeness, reliability

## 🚨 Risk Considerations

### Important Disclaimers
⚠️ **This application is for educational and research purposes only**
⚠️ **Not financial advice - consult qualified professionals**
⚠️ **Past performance does not guarantee future results**
⚠️ **All investments carry risk of loss**

### Risk Management Features
- Portfolio diversification analysis
- Risk tolerance assessment
- Volatility estimation
- Stress testing capabilities

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt
pip install -e .

# Install pre-commit hooks
pre-commit install
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Financial Data**: Yahoo Finance, Alpha Vantage
- **ML Frameworks**: PyTorch, Transformers, scikit-learn
- **Vector Database**: ChromaDB
- **Web Framework**: FastAPI
- **Experiment Tracking**: MLflow

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation at `/docs`
- Review example scripts in `/scripts`

---

**Built with ❤️ for the financial community**

*Remember: This tool is designed to augment human decision-making, not replace professional financial advice. Always do your own research and consult with qualified financial advisors.*