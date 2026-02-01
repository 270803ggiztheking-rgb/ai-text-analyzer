# 🤖 AI Text Analyzer

Production-ready NLP microservice for text analysis. Sentiment analysis, entity extraction, summarization, and keyword extraction via REST API.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green)
![NLP](https://img.shields.io/badge/NLP-AI-purple)

## ⚡ Features

- 🎭 **Sentiment Analysis** - Positive/Negative/Neutral classification
- 🔍 **Entity Extraction** - Emails, URLs, phones, dates, money, names
- 📝 **Text Summarization** - Extractive summarization
- 🔑 **Keyword Extraction** - Top keywords with frequency scores
- 🌐 **Full Analysis** - All features in one call

## 🚀 Quick Start

```bash
git clone https://github.com/270803ggiztheking-rgb/ai-text-analyzer.git
cd ai-text-analyzer
pip install -r requirements.txt
uvicorn src.main:app --reload
```

Open **<http://localhost:8000/docs>** for interactive API docs.

## 📖 API Usage

### Sentiment Analysis

```bash
curl -X POST http://localhost:8000/analyze/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing!"}'
```

Response:

```json
{
  "sentiment": "positive",
  "confidence": 1.0,
  "scores": {"positive": 1.0, "negative": 0.0, "neutral": 0.0}
}
```

### Entity Extraction

```bash
curl -X POST http://localhost:8000/analyze/entities \
  -H "Content-Type: application/json" \
  -d '{"text": "Contact john@email.com or call 555-123-4567"}'
```

### Full Analysis

```bash
curl -X POST http://localhost:8000/analyze/all \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here..."}'
```

## 📊 Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/analyze/sentiment` | POST | Sentiment classification |
| `/analyze/entities` | POST | Entity extraction |
| `/analyze/summary` | POST | Text summarization |
| `/analyze/keywords` | POST | Keyword extraction |
| `/analyze/all` | POST | Complete analysis |

## 🛠 Tech Stack

- **FastAPI** - High-performance API framework
- **Pydantic** - Data validation
- **Python 3.9+** - Core language

## 🔮 Roadmap

- [ ] Transformer-based sentiment (HuggingFace)
- [ ] Named Entity Recognition (spaCy)
- [ ] Language detection
- [ ] Batch processing
- [ ] Docker deployment

## 📄 License

MIT

## 👤 Author

**Gael L. Chulim G.**  
[LinkedIn](https://www.linkedin.com/in/gael-chulim) | [GitHub](https://github.com/270803ggiztheking-rgb)
