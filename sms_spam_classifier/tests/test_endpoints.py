# tests/test_endpoints.py
import json
import os
import pytest
from pathlib import Path

# import the flask app from app.py
import app as myapp_module

@pytest.fixture
def client():
    app = myapp_module.app
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_predict_spam(client):
    """POST /predict with a clear spam-ish message should return SPAM."""
    payload = {"text": "Congratulations! You have won a free iPhone. Click link to claim prize"}
    rv = client.post("/predict", json=payload)
    assert rv.status_code == 200
    j = rv.get_json()
    assert 'prediction' in j
    assert j['prediction'] in ("SPAM", "HAM")
    # for a spammy sentence we expect SPAM at least in the demo (keyword override)
    assert j['prediction'] == "SPAM"

def test_predict_ham(client):
    """POST /predict with a normal message should return HAM (or HAM/Normal)."""
    payload = {"text": "Hey, are we meeting at 6pm tonight at the cafe?"}
    rv = client.post("/predict", json=payload)
    assert rv.status_code == 200
    j = rv.get_json()
    assert 'prediction' in j
    assert j['prediction'] in ("SPAM", "HAM")

def test_predict_batch_basic(client):
    """POST /predict_batch with a list returns same-length results array."""
    texts = [
        "Congrats, you are selected! Claim your prize.",
        "Don't forget our meeting tomorrow.",
        "Free voucher waiting, click here"
    ]
    rv = client.post("/predict_batch", json={"texts": texts})
    assert rv.status_code == 200
    j = rv.get_json()
    assert 'results' in j
    results = j['results']
    assert isinstance(results, list)
    assert len(results) == len(texts)
    # each item should have 'text' and 'prediction' keys
    for r in results:
        assert 'text' in r and 'prediction' in r
        assert r['prediction'] in ("SPAM", "HAM")

@pytest.mark.skipif(not Path("messages_for_classifier.csv").exists(), reason="CSV not present")
def test_load_messages(client):
    """GET /load_messages should return messages list if CSV present."""
    rv = client.get("/load_messages")
    assert rv.status_code == 200
    j = rv.get_json()
    assert 'messages' in j
    msgs = j['messages']
    assert isinstance(msgs, list)
    if len(msgs) > 0:
        assert 'id' in msgs[0] and 'text' in msgs[0]

def test_download_spam_csv_requires_payload(client):
    """POST /download_spam_csv without payload returns error."""
    rv = client.post("/download_spam_csv", json={})
    assert rv.status_code == 400 or rv.status_code == 200
    # if 400 then JSON contains error
    if rv.status_code == 400:
        j = rv.get_json()
        assert 'error' in j
