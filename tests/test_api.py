import pytest
from fastapi.testclient import TestClient

SESSION = "session-123"


def upload(client: TestClient, name: str, data: bytes, strategy: str = "recursive"):
    return client.post(
        "/api/v1/documents", files={"file": (name, data)}, data={"strategy": strategy}
    )


def say(client: TestClient, message: str) -> dict:
    response = client.post("/api/v1/chat", json={"session_id": SESSION, "message": message})
    assert response.status_code == 200, response.text
    return response.json()


def test_upload_is_idempotent(client: TestClient) -> None:
    first = upload(client, "a.txt", b"Annual leave is 18 days.")
    second = upload(client, "a.txt", b"Annual leave is 18 days.")
    other = upload(client, "a.txt", b"Annual leave is 18 days.", "fixed")
    assert first.status_code == 201
    assert first.json()["id"] == second.json()["id"] != other.json()["id"]


def test_upload_errors(client: TestClient) -> None:
    assert upload(client, "a.docx", b"x").status_code == 415
    assert upload(client, "a.pdf", b"not a pdf").status_code == 415
    assert upload(client, "a.txt", b"   ").status_code == 422
    assert upload(client, "a.txt", b"x" * 10_001).status_code == 413
    assert upload(client, "a.txt", b"x", "magic").status_code == 422


def test_question_returns_sources(client: TestClient, llm) -> None:
    upload(client, "a.txt", b"Annual leave is 18 days.")
    llm.routes.append({"intent": "question", "standalone_question": "annual leave days"})
    body = say(client, "how much leave?")
    assert body["sources"][0]["filename"] == "a.txt"


def test_no_documents_means_no_invented_answer(client: TestClient, llm) -> None:
    llm.routes.append({"intent": "question", "standalone_question": "anything"})
    assert "couldn't find" in say(client, "anything")["answer"]


def test_multi_turn_booking_needs_confirmation(client: TestClient, llm) -> None:
    llm.routes += [
        {"intent": "booking", "slots": {"name": "Asha", "email": "asha@example.com"}},
        {"intent": "booking", "slots": {"date": "2099-05-04", "time": "14:00"}},
        {"intent": "confirm"},
    ]
    assert "date, time" in say(client, "book an interview")["answer"]
    second = say(client, "4 May 2099 at 2pm")
    assert second["booking"] is None and "confirm" in second["answer"]
    assert say(client, "yes")["booking"]["name"] == "Asha"


def test_confirm_without_summary_does_not_book(client: TestClient, llm) -> None:
    llm.routes.append(
        {
            "intent": "confirm",
            "slots": {"name": "A", "email": "a@example.com", "date": "2099-01-01", "time": "10:00"},
        }
    )
    assert say(client, "yes")["booking"] is None


ASHA = {"name": "Asha", "email": "asha@example.com", "date": "2099-05-04", "time": "14:00"}


def book(client: TestClient, llm, session: str, slots: dict) -> dict:
    llm.routes += [{"intent": "booking", "slots": slots}, {"intent": "confirm"}]
    for message in ("book", "yes"):
        body = client.post("/api/v1/chat", json={"session_id": session, "message": message}).json()
        if "confirm:" not in body["answer"]:
            break
    return body


def test_slot_cannot_be_double_booked(client: TestClient, llm) -> None:
    assert book(client, llm, "session-aaa", ASHA)["booking"]
    llm.routes.clear()
    other = {**ASHA, "name": "Ben", "email": "ben@example.com"}
    body = book(client, llm, "session-bbb", other)
    assert body["booking"] is None and "isn't available" in body["answer"]
    assert "15:00" in body["answer"]


@pytest.mark.parametrize("date,time", [("2099-05-08", "14:00"), ("2099-05-04", "14:30")])
def test_outside_schedule_is_rejected(client: TestClient, llm, date: str, time: str) -> None:
    body = book(client, llm, "session-ccc", {**ASHA, "date": date, "time": time})
    assert body["booking"] is None


def test_tenants_and_document_filter(client: TestClient, llm) -> None:
    client.app.state.container.settings.api_keys = "alice:ka,bob:kb"

    def add(key: str, text: str) -> str:
        response = client.post(
            "/api/v1/documents", files={"file": ("d.txt", text)}, headers={"X-API-Key": key}
        )
        return response.json()["id"]

    def ask(key: str, ids: list[str] | None = None) -> set[str]:
        llm.routes.append({"intent": "question", "standalone_question": "leave days"})
        payload = {"session_id": SESSION, "message": "leave?", "document_ids": ids}
        response = client.post("/api/v1/chat", json=payload, headers={"X-API-Key": key})
        return {s["document_id"] for s in response.json()["sources"]}

    first, second = add("ka", "leave days are 18"), add("ka", "leave days are 20")
    theirs = add("kb", "leave days are 30")
    assert ask("ka") == {first, second}
    assert ask("ka", [second]) == {second}
    assert ask("kb", [first]) == set()
    assert ask("kb") == {theirs}
    assert (
        client.post("/api/v1/chat", json={"session_id": SESSION, "message": "x"}).status_code == 401
    )
