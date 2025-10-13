from app.app import create_app


def test_predict_endpoint():
    app = create_app()
    client = app.test_client()

    res = client.post("/predict", json={"text": "I love this product!"})
    assert res.status_code == 200
    data = res.get_json()
    assert isinstance(data, list)
    assert "label" in data[0]

    # test error case
    res2 = client.post("/predict", json={})
    assert res2.status_code == 400