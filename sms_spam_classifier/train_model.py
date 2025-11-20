import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import nltk
import re

nltk.download('stopwords')

# Load dataset
df = pd.read_csv('data/SMSSpamCollection', sep='\t', header=None, names=['label','text'])

def clean_text(s):
    s = s.lower()
    s = re.sub(r"http\S+", 'url', s)
    s = re.sub(r"\d+", 'number', s)
    s = re.sub(r"[^a-z0-9\s]", ' ', s)
    s = re.sub(r"\s+", ' ', s).strip()
    return s

df['text_clean'] = df['text'].astype(str).apply(clean_text)

X = df['text_clean']
y = df['label'].map({'ham':0,'spam':1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.95, min_df=2, ngram_range=(1,2))),
    ('clf', LinearSVC(max_iter=10000))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(pipeline, 'model.joblib')
print("Saved model.joblib")
