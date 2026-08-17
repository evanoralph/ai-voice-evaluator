from fastapi.testclient import TestClient

from autoace.api.main import app


def test_health_and_login_and_batch_flow():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    bad = client.post("/auth/login", json={"email": "x", "password": "y"})
    assert bad.status_code == 401
    ok = client.post("/auth/login", json={"email": "evaluator@autoace.local", "password": "changeme"})
    assert ok.status_code == 200
    created = client.post("/batches")
    assert created.status_code == 200
    batch_id = created.json()["id"]
    got = client.get(f"/batches/{batch_id}")
    assert got.status_code == 200
    assert got.json()["id"] == batch_id
