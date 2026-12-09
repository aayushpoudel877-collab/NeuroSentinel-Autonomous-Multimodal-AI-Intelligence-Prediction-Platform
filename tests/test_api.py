from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_text():
    response = client.post("/v1/text/analyze", json={"text": "great successful improvement"})
    assert response.status_code == 200
    assert response.json()["label"] == "positive"

def test_forecast():
    response = client.post("/v1/forecast", json={"values": [1,2,3,4,5,6,7,8,9,10], "horizon": 3})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 3


def test_fusion_and_drift():
    fusion=client.post("/v1/fusion",json={"signals":[{"score":0.8,"confidence":0.9},{"score":0.2,"confidence":0.5}]})
    assert fusion.status_code==200
    assert fusion.json()["sources"]==2
    drift=client.post("/v1/drift",json={"reference":[1,2,3,4,5,6,7,8],"current":[2,3,4,5,6,7,8,9]})
    assert drift.status_code==200
    assert "drift_score" in drift.json()


def test_inference_is_counted_and_results_are_sensible():
    before=client.get("/metrics").json()["calls"]
    text=client.post("/v1/text/analyze",json={"text":"The new release is fantastic and customers love it"}).json()
    anomaly=client.post("/v1/anomaly",json={"values":[10,11,10,12,95,11,10,12,11]}).json()
    assert text["label"]=="positive"
    assert anomaly["anomalies"]==[4]
    after=client.get("/metrics").json()
    assert after["calls"]==before+2 and after["by_model"]["text"]>=1


def test_dashboard_is_served_and_bad_images_are_rejected():
    page=client.get("/")
    assert page.status_code==200 and "NeuroSentinel" in page.text
    bad=client.post("/v1/vision/classify",files={"file":("x.png",b"not an image","image/png")})
    assert bad.status_code==422
