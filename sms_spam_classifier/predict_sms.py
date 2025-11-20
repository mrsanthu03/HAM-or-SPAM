import joblib
import re

def clean_text(s):
    s = s.lower()
    s = re.sub(r"http\S+", 'url', s)
    s = re.sub(r"\d+", 'number', s)
    s = re.sub(r"[^a-z0-9\s]", ' ', s)
    s = re.sub(r"\s+", ' ', s).strip()
    return s

model = joblib.load('model.joblib')

while True:
    sms = input("Enter SMS (or q to quit): ")
    if sms.lower() == "q":
        break

    preprocessed = clean_text(sms)
    prediction = model.predict([preprocessed])[0]
    print("Prediction:", "spam" if prediction == 1 else "ham")
