from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_elasticity_is_negative():
    r = client.get("/elasticity")
    assert r.status_code == 200
    assert r.json()["regular_elasticity"]["estimate"] < 0


def test_price_cut_raises_volume():
    r = client.post("/whatif", json={"price_change_pct": -10})
    body = r.json()
    assert r.status_code == 200
    assert body["volume_change_pct"] > 0
    lo, hi = body["volume_change_pct_ci95"]
    assert lo <= body["volume_change_pct"] <= hi


def test_price_rise_lowers_volume_and_promoted_is_less_sensitive():
    regular = client.post("/whatif", json={"price_change_pct": 10}).json()
    promoted = client.post("/whatif", json={"price_change_pct": 10, "promoted": True}).json()
    assert regular["volume_change_pct"] < 0
    assert promoted["volume_change_pct"] > regular["volume_change_pct"]


def test_large_change_warns():
    assert "warning" in client.post("/whatif", json={"price_change_pct": -40}).json()


def test_invalid_input_rejected():
    assert client.post("/whatif", json={"price_change_pct": -150}).status_code == 422
    assert client.post("/whatif", json={}).status_code == 422
