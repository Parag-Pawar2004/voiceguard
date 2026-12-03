"""API tests against the packaged ONNX INT8 model (skipped if not exported yet)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/v3"
pytestmark = pytest.mark.skipif(not any(MODEL_DIR.glob("voiceguard_v3_int8.onnx*")), reason="ONNX model not exported")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.server import app
    return TestClient(app)


def test_health(client):
    r = client.get("/healthz").json()
    assert r["status"] == "ok" and r["runtime"].startswith("onnxruntime")


@pytest.mark.parametrize("name,label", [("real_1_LA_E_9419336.wav", "real"), ("fake_A18_1_LA_E_3052952.wav", "fake")])
def test_detect_examples(client, name, label):
    with open(ROOT / "assets/examples" / name, "rb") as f:
        r = client.post("/v1/detect", files={"file": (name, f, "audio/wav")})
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["p_real"] <= 1 and j["verdict"] == label
    assert len(j["saliency"]["t"]) == len(j["saliency"]["w"])


def test_detect_mp3_upload(client):
    import subprocess
    mp3 = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(ROOT / "assets/examples/real_2_LA_E_9715681.wav"),
                          "-f", "mp3", "pipe:1"], capture_output=True, check=True).stdout
    r = client.post("/v1/detect", files={"file": ("clip.mp3", mp3, "audio/mpeg")})
    assert r.status_code == 200


def test_rejects_garbage(client):
    r = client.post("/v1/detect", files={"file": ("x.wav", b"not audio", "audio/wav")})
    assert r.status_code == 415


def test_stream(client):
    import soundfile as sf
    wav, _ = sf.read(ROOT / "assets/examples/real_1_LA_E_9419336.wav", dtype="float32")
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
    msgs = []
    with client.websocket_connect("/v1/stream") as ws:
        for i in range(0, len(pcm), 4000):           # 0.25 s chunks
            ws.send_bytes(pcm[i:i + 4000].tobytes())
            if (i + 4000) % 16000 == 0 and i + 4000 >= 32000:
                msgs.append(ws.receive_json())
    assert msgs and all(0 <= m["p_real"] <= 1 for m in msgs)


def test_metrics(client):
    assert "voiceguard_requests_total" in client.get("/metrics").text


def test_server_imports_without_torch():
    """The serving path must not pull in PyTorch (keeps the Docker image small)."""
    import subprocess
    import sys
    code = "import sys; import api.server; assert 'torch' not in sys.modules, 'torch imported'"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_modes_are_ordered(client):
    """Stricter operating points must use higher thresholds (harder to be called real)."""
    m = client.get("/healthz").json()["modes"]
    assert m["balanced"] < m["strict"] < m["paranoid"]


def test_detect_with_mode(client):
    name = "fake_A18_1_LA_E_3052952.wav"
    with open(ROOT / "assets/examples" / name, "rb") as f:
        data = f.read()
    j = client.post("/v1/detect?mode=paranoid", files={"file": (name, data, "audio/wav")}).json()
    assert j["mode"] == "paranoid" and j["verdict"] == "fake"
    assert j["threshold"] == client.get("/healthz").json()["modes"]["paranoid"]
    r = client.post("/v1/detect?mode=loose", files={"file": (name, data, "audio/wav")})
    assert r.status_code == 422
