"""
AI Text Analyzer - Sentiment & Entity Extraction API
Built with FastAPI + Transformers
Production-ready NLP microservice
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import re
from collections import Counter

app = FastAPI(
    title="AI Text Analyzer",
    description="NLP API for sentiment analysis, entity extraction, and text summarization",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Models
class TextInput(BaseModel):
    text: str
    language: Optional[str] = "en"

class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    scores: dict

class EntityResponse(BaseModel):
    text: str
    entities: List[dict]
    count: int

class SummaryResponse(BaseModel):
    original_text: str
    summary: str
    compression_ratio: float

class KeywordsResponse(BaseModel):
    text: str
    keywords: List[dict]
    word_count: int

# Simple sentiment analysis (rule-based for demo - replace with transformers in production)
POSITIVE_WORDS = {'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'love', 'best', 'happy', 'joy', 'perfect', 'awesome', 'brilliant', 'outstanding', 'superb', 'bueno', 'excelente', 'increíble', 'fantástico', 'maravilloso'}
NEGATIVE_WORDS = {'bad', 'terrible', 'awful', 'horrible', 'hate', 'worst', 'poor', 'disappointing', 'sad', 'angry', 'fail', 'wrong', 'broken', 'useless', 'malo', 'terrible', 'horrible', 'odio', 'triste'}

def analyze_sentiment(text: str) -> dict:
    words = set(text.lower().split())
    pos_count = len(words & POSITIVE_WORDS)
    neg_count = len(words & NEGATIVE_WORDS)
    total = pos_count + neg_count
    
    if total == 0:
        return {"sentiment": "neutral", "confidence": 0.5, "scores": {"positive": 0.33, "negative": 0.33, "neutral": 0.34}}
    
    pos_score = pos_count / total
    neg_score = neg_count / total
    
    if pos_score > neg_score:
        sentiment = "positive"
        confidence = pos_score
    elif neg_score > pos_score:
        sentiment = "negative"
        confidence = neg_score
    else:
        sentiment = "neutral"
        confidence = 0.5
    
    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 3),
        "scores": {
            "positive": round(pos_score, 3),
            "negative": round(neg_score, 3),
            "neutral": round(1 - pos_score - neg_score, 3) if pos_score + neg_score < 1 else 0
        }
    }

# Entity extraction (pattern-based)
def extract_entities(text: str) -> List[dict]:
    entities = []
    
    # Email pattern
    emails = re.findall(r'\b[\w.-]+@[\w.-]+\.\w+\b', text)
    for email in emails:
        entities.append({"text": email, "type": "EMAIL", "start": text.find(email)})
    
    # URL pattern
    urls = re.findall(r'https?://\S+', text)
    for url in urls:
        entities.append({"text": url, "type": "URL", "start": text.find(url)})
    
    # Phone pattern
    phones = re.findall(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text)
    for phone in phones:
        entities.append({"text": phone, "type": "PHONE", "start": text.find(phone)})
    
    # Money pattern
    money = re.findall(r'\$[\d,]+(?:\.\d{2})?', text)
    for m in money:
        entities.append({"text": m, "type": "MONEY", "start": text.find(m)})
    
    # Date patterns
    dates = re.findall(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b', text)
    for date in dates:
        entities.append({"text": date, "type": "DATE", "start": text.find(date)})
    
    # Capitalized words (potential names/organizations)
    caps = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    for cap in caps[:10]:  # Limit to 10
        if len(cap) > 2 and cap not in ['The', 'This', 'That', 'These', 'Those']:
            entities.append({"text": cap, "type": "PROPER_NOUN", "start": text.find(cap)})
    
    return entities

# Simple extractive summarization
def summarize_text(text: str, ratio: float = 0.3) -> str:
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) <= 2:
        return text
    
    # Score sentences by word frequency
    words = text.lower().split()
    word_freq = Counter(words)
    
    sentence_scores = []
    for sent in sentences:
        score = sum(word_freq.get(w.lower(), 0) for w in sent.split())
        sentence_scores.append((sent, score))
    
    sentence_scores.sort(key=lambda x: x[1], reverse=True)
    num_sentences = max(1, int(len(sentences) * ratio))
    
    top_sentences = [s[0] for s in sentence_scores[:num_sentences]]
    # Maintain original order
    summary_sentences = [s for s in sentences if s in top_sentences]
    
    return '. '.join(summary_sentences) + '.'

# Keyword extraction
def extract_keywords(text: str, top_n: int = 10) -> List[dict]:
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'and', 'but', 'if', 'or', 'because', 'until', 'while', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who', 'whom'}
    
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    words = [w for w in words if w not in stop_words]
    
    word_freq = Counter(words)
    total = len(words)
    
    keywords = []
    for word, count in word_freq.most_common(top_n):
        keywords.append({
            "word": word,
            "count": count,
            "frequency": round(count / total, 4) if total > 0 else 0
        })
    
    return keywords

# API Endpoints
@app.get("/")
async def root():
    return {
        "name": "AI Text Analyzer",
        "version": "1.0.0",
        "endpoints": ["/analyze/sentiment", "/analyze/entities", "/analyze/summary", "/analyze/keywords"]
    }

@app.post("/analyze/sentiment", response_model=SentimentResponse)
async def sentiment_analysis(data: TextInput):
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    result = analyze_sentiment(data.text)
    return SentimentResponse(
        text=data.text,
        sentiment=result["sentiment"],
        confidence=result["confidence"],
        scores=result["scores"]
    )

@app.post("/analyze/entities", response_model=EntityResponse)
async def entity_extraction(data: TextInput):
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    entities = extract_entities(data.text)
    return EntityResponse(
        text=data.text,
        entities=entities,
        count=len(entities)
    )

@app.post("/analyze/summary")
async def text_summarization(data: TextInput):
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    summary = summarize_text(data.text)
    return SummaryResponse(
        original_text=data.text,
        summary=summary,
        compression_ratio=round(len(summary) / len(data.text), 2)
    )

@app.post("/analyze/keywords", response_model=KeywordsResponse)
async def keyword_extraction(data: TextInput):
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    keywords = extract_keywords(data.text)
    word_count = len(data.text.split())
    
    return KeywordsResponse(
        text=data.text,
        keywords=keywords,
        word_count=word_count
    )

@app.post("/analyze/all")
async def full_analysis(data: TextInput):
    """Run all analyses on the text"""
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    return {
        "text": data.text,
        "sentiment": analyze_sentiment(data.text),
        "entities": extract_entities(data.text),
        "summary": summarize_text(data.text),
        "keywords": extract_keywords(data.text)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
