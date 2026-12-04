import asyncio

from app.config import settings
import app.memory.service as memory_service


class _FakeResult:
    def __init__(self, rows):
        self.rows = rows


class _FakeDB:
    def __init__(self):
        self._list_calls = 0
        self.delete_calls: list[tuple[str, str]] = []

    def list_rows(self, **kwargs):
        self._list_calls += 1
        if self._list_calls == 1:
            return _FakeResult(
                [
                    {"$id": "m1"},
                    {"$id": "m2"},
                ]
            )
        return _FakeResult([])

    def delete_row(self, database_id, table_id, row_id):
        self.delete_calls.append((table_id, row_id))


def test_delete_chat_data_removes_messages_and_chat(monkeypatch):
    fake_db = _FakeDB()
    monkeypatch.setattr(memory_service, "_get_db", lambda: fake_db)

    result = asyncio.run(memory_service.delete_chat_data("chat-123"))

    assert result["messages_deleted"] == 2
    assert result["chat_deleted"] is True

    assert (
        settings.appwrite_messages_collection_id,
        "m1",
    ) in fake_db.delete_calls
    assert (
        settings.appwrite_messages_collection_id,
        "m2",
    ) in fake_db.delete_calls
    assert (
        settings.appwrite_chats_collection_id,
        "chat-123",
    ) in fake_db.delete_calls
