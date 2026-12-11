from sklearn.datasets import load_digits

from app.main import app

client = app.test_client()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_predict_known_digit():
    digits = load_digits()
    image, label = digits.data[0].tolist(), int(digits.target[0])
    response = client.post("/predict", json={"pixels": image})
    assert response.status_code == 200
    body = response.get_json()
    assert body["digit"] == label
    assert 0 <= body["confidence"] <= 1


def test_predict_rejects_wrong_length():
    response = client.post("/predict", json={"pixels": [0] * 10})
    assert response.status_code == 400


def test_predict_rejects_out_of_range_values():
    response = client.post("/predict", json={"pixels": [99] * 64})
    assert response.status_code == 400
