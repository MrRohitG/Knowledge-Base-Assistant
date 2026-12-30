import time
import unittest
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.chunking import TextChunk
from backend.main import app
from backend.storage import add_document_chunks, list_chunks, list_documents
from backend.vectorization import start_vectorization


class BackendRegressionTests(unittest.TestCase):
    def test_decimal_search_limit_is_accepted_and_clamped(self) -> None:
        response = TestClient(app).post(
            "/api/search",
            json={"query": "example", "mode": "bm25", "k": 2.5},
        )

        self.assertEqual(response.status_code, 200, response.text)

    def test_reupload_during_vectorization_restarts_for_new_chunks(self) -> None:
        source = "vectorization-race-regression.txt"
        worker_started = Event()
        release_worker = Event()
        call_count = 0

        def delayed_embedding(_text: str) -> list[float]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                worker_started.set()
                if not release_worker.wait(5):
                    raise TimeoutError("Test did not release the first worker.")
            return [1.0, 0.0]

        add_document_chunks(
            source,
            [TextChunk(source, "txt", None, "old content")],
        )

        with patch(
            "backend.vectorization.embed_text_with_retry",
            side_effect=delayed_embedding,
        ):
            self.assertTrue(start_vectorization(source))
            self.assertTrue(worker_started.wait(2))

            add_document_chunks(
                source,
                [TextChunk(source, "txt", None, "new content")],
            )
            self.assertFalse(start_vectorization(source))
            release_worker.set()

            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                chunks = list_chunks(source)
                if chunks and chunks[0].embedding is not None:
                    break
                time.sleep(0.01)

        chunks = list_chunks(source)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content, "new content")
        self.assertIsNotNone(chunks[0].embedding)
        document = next(item for item in list_documents() if item["source"] == source)
        self.assertFalse(document["vectorizing"])


if __name__ == "__main__":
    unittest.main()
