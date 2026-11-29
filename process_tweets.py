import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# 1️⃣ Text Cleaning Functions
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

# 2️⃣ Load Dataset
df = pd.read_csv('data/cyberbullying_tweets.csv')
print("Columns:", df.columns)

# 👇 Use actual text and label column names
text_column = 'tweet_text'    # change this if your CSV uses a different name
label_column = 'cyberbullying_type'  # replace this too if needed

# 3️⃣ Preprocess Text
df['cleaned_text'] = df[text_column].apply(clean_text)
df['cleaned_text'] = df['cleaned_text'].apply(remove_stopwords)

# 4️⃣ Feature Extraction
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df['cleaned_text'])
y = df[label_column]

# 5️⃣ Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Train Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 7️⃣ Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# 8️⃣ Save Model & Vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print("✅ Model and vectorizer saved successfully.")
