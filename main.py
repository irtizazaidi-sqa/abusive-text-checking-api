from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (if not already downloaded)
try:
    stop_words = set(stopwords.words('english'))
except:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

# Text cleaning functions (same as training)
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def remove_stopwords(text):
    return " ".join([word for word in text.split() if word not in stop_words])

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Define abusive keywords
abusive_keywords = ["stupid", "idiot", "dumb", "ugly", "worthless"]

# Create FastAPI app
app = FastAPI()

# Enable CORS (so frontend/web apps can access the API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Use ["*"] to allow all domains during development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define expected input format
class Message(BaseModel):
    text: str

# Define prediction route
@app.post("/predict")
def predict(msg: Message):
    text = msg.text.lower()
    
    # Keyword-based detection
    for word in abusive_keywords:
        if word in text:
            return {
                "text": msg.text,
                "result": "bullying",
                "confidence": "100%",
                "reason": f"Keyword match: '{word}'"
            }

    # ML-based prediction - APPLY SAME PREPROCESSING AS TRAINING
    cleaned = clean_text(msg.text)
    cleaned = remove_stopwords(cleaned)
    vec = vectorizer.transform([cleaned])  # Use cleaned text, not raw text
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = f"{np.max(prob) * 100:.0f}%"

    return {
        "text": msg.text,
        "result": pred,
        "confidence": confidence,
        "reason": "ML classification"
    }
