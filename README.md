# Abusive Text Checking API

A Python API that detects abusive and cyberbullying text, built as a university project to address content moderation gaps on local platforms.

## How it works
- Built with FastAPI
- A keyword check runs first for obvious abusive words
- Otherwise the text is cleaned (links, mentions, hashtags and stopwords removed), converted to TF-IDF features and classified by a Logistic Regression model
- Each response includes the result, a confidence score and the reason

## Setup
1. `pip install -r requirements.txt`
2. 2. Download a cyberbullying tweets dataset with `tweet_text` and `cyberbullying_type` columns (the Kaggle "Cyberbullying Classification" dataset) and place it at `data/cyberbullying_tweets.csv`
3. `python process_tweets.py` (trains the model and saves `model.pkl` and `vectorizer.pkl`)
4. `uvicorn main:app --reload`

## Endpoint
`POST /predict`

Request:
```json
{ "text": "your message here" }
```

Response:
```json
{
  "text": "your message here",
  "result": "label",
  "confidence": "87%",
  "reason": "ML classification"
}
```

## Testing
API tested with Postman.
