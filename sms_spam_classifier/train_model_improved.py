# train_model_improved.py
import re
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import nltk

ROOT = Path(__file__).parent
DATA_PATH = ROOT / 'data' / 'SMSSpamCollection'

# Ensure data exists
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Place SMSSpamCollection in data/")

# Download stopwords quietly (we won't remove them now, but keep nltk available)
nltk.download('stopwords', quiet=True)

def clean_text(s: str) -> str:
    """Lightweight cleaning: lowercase, mask URLs/numbers, remove punctuation, normalize spaces.
       Note: we intentionally DO NOT remove stopwords because small tokens can be important for spam."""
    s = str(s).lower()
    s = re.sub(r"http\S+", "url", s)
    s = re.sub(r"\d+", "number", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# Load dataset
df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=['label','text'])
df['text_clean'] = df['text'].apply(clean_text)

X = df['text_clean']
y = df['label'].map({'ham':0, 'spam':1})

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Pipeline: TF-IDF (with optional n-grams) + LinearSVC
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),  # vectorizer removes English stopwords in tfidf stage
    ('clf', LinearSVC(class_weight='balanced', max_iter=20000))
])

# Grid: include bigrams and a wider range of C
param_grid = {
    'tfidf__ngram_range': [(1,1), (1,2)],
    'tfidf__min_df': [1,2],
    'clf__C': [0.01, 0.1, 1, 5, 10, 20]
}

gs = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
print("Starting GridSearchCV (this may take a few minutes)...")
gs.fit(X_train, y_train)

print("\n--- GridSearch complete ---")
print("Best params:", gs.best_params_)
best = gs.best_estimator_

y_pred = best.predict(X_test)
print("\nTest set results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Try ROC-AUC (using decision_function)
try:
    y_score = best.decision_function(X_test)
    auc = roc_auc_score(y_test, y_score)
    print("ROC-AUC:", auc)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0,1],[0,1],'--',alpha=0.5)
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend()
    plt.tight_layout()
    plt.savefig('roc_curve.png')
    print("Saved roc_curve.png")
except Exception as e:
    print("ROC not available:", e)

# Save the best model
joblib.dump(best, 'model_improved.joblib')
print("Saved model_improved.joblib")
