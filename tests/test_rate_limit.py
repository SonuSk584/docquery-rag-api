from fastapi.testclient import TestClient


def test_chat_is_limited(client: TestClient, llm) -> None:
    client.app.state.container.settings.chat_rate_limit = 2
    llm.routes += [{"intent": "question"}, {"intent": "question"}]
    payload = {"session_id": "session-rate", "message": "hello"}
    codes = [client.post("/api/v1/chat", json=payload).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    blocked = client.post("/api/v1/chat", json=payload)
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60


def test_upload_limit_is_separate(client: TestClient) -> None:
    client.app.state.container.settings.upload_rate_limit = 1
    codes = [
        client.post("/api/v1/documents", files={"file": ("a.txt", b"text")}).status_code
        for _ in range(2)
    ]
    assert codes == [201, 429]
