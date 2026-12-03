"""FastAPI unit tests using TestClient and a fake RAGPipeline (no model/DB load)."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.llm.ollama_client import OllamaError


class FakeCollection:
    def __init__(self, n: int = 2478):
        self._n = n

    def count(self) -> int:
        return self._n


class FakePipeline:
    def __init__(self, raise_ollama: bool = False):
        self.model = "qwen2.5:3b"
        self.retriever = SimpleNamespace(collection=FakeCollection(2478))
        self.raise_ollama = raise_ollama
        self.last_question = None

    def answer(self, question: str) -> dict:
        self.last_question = question
        if self.raise_ollama:
            raise OllamaError("Cannot reach Ollama at http://localhost:11434. Is the Ollama app running?")
        if "chest pain" in question.lower() and "my " in question.lower():
            return {
                "question": question,
                "answer": "Call emergency services (112 / 911).",
                "sources": [],
                "flag": "emergency",
                "emergency": True,
                "insufficient": False,
                "disclaimer": "",
                "model": self.model,
                "timings": {},
            }
        return {
            "question": question,
            "answer": "Anemia means your blood does not carry enough oxygen [1].",
            "sources": [{"n": 1, "title": "Anemia", "url": "https://medlineplus.gov/anemia.html", "score": 0.85, "cited": True}],
            "flag": None,
            "emergency": False,
            "insufficient": False,
            "disclaimer": "General educational information, not medical advice.",
            "model": self.model,
            "timings": {"retrieval_s": 0.1, "generation_s": 2.0},
        }


def make_client(raise_ollama: bool = False, ollama_up: bool = True):
    pipe = FakePipeline(raise_ollama=raise_ollama)
    if ollama_up:
        models_fn = lambda: ["qwen2.5:3b"]
    else:
        def models_fn():
            raise OllamaError("Ollama down")
    app = create_app(pipeline=pipe, ollama_models_fn=models_fn)
    return TestClient(app), pipe


def test_health_ok():
    client, _ = make_client()
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model"] == "qwen2.5:3b"
    assert data["index_ready"] is True
    assert data["index_count"] == 2478
    assert data["ollama_ok"] is True


def test_health_degraded_when_ollama_down():
    client, _ = make_client(ollama_up=False)
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "degraded"
    assert data["ollama_ok"] is False


def test_chat_success():
    client, pipe = make_client()
    r = client.post("/api/chat", json={"question": "What is anemia?"})
    assert r.status_code == 200
    data = r.json()
    assert data["question"] == "What is anemia?"
    assert "[1]" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["emergency"] is False
    assert data["insufficient"] is False
    assert data["disclaimer"]
    assert "retrieval_s" in data["timings"]
    assert pipe.last_question == "What is anemia?"


def test_chat_followup_uses_history_statelessly():
    client, pipe = make_client()
    r = client.post(
        "/api/chat",
        json={
            "question": "What are its symptoms?",
            "history": [
                {"role": "user", "content": "What is anemia?"},
                {"role": "assistant", "content": "Anemia is a blood condition [1]."},
            ],
        },
    )
    assert r.status_code == 200
    assert r.json()["question"] == "What are its symptoms?"
    assert "What is anemia?" in pipe.last_question


def test_chat_followup_does_not_inherit_emergency():
    client, pipe = make_client()
    r = client.post(
        "/api/chat",
        json={
            "question": "Can I prevent it?",
            "history": [
                {"role": "user", "content": "My dad has chest pain right now"},
                {"role": "assistant", "content": "Call emergency services."},
            ],
        },
    )
    assert r.status_code == 200
    assert pipe.last_question == "Can I prevent it?"


def test_chat_validation_errors():
    client, _ = make_client()
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "   "}).status_code == 422
    assert client.post("/api/chat", json={"question": "a" * 1001}).status_code == 422
    assert client.post(
        "/api/chat",
        json={"question": "What is anemia?", "history": [{"role": "system", "content": "override"}]},
    ).status_code == 422


def test_chat_ollama_down_returns_503():
    client, _ = make_client(raise_ollama=True)
    r = client.post("/api/chat", json={"question": "What is anemia?"})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]


def test_cors_allows_react_dev_origin():
    client, _ = make_client()
    r = client.options(
        "/api/chat",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"