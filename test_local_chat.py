import json
import os
import tempfile
import unittest
from unittest.mock import patch

import local_chat
from src.layers.front_room_controller import FrontRoomController


class TestLocalChatMemoryAndRoles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_warehouse.db")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_build_controller_defaults_and_sqlite_roundtrip(self) -> None:
        controller = local_chat.build_controller(
            max_context_tokens=1764,
            db_path=self.db_path,
            use_local_embeddings=True,
        )
        self.assertEqual(controller.active_window_size, 8)
        self.assertEqual(controller.max_context_tokens, 1764)
        self.assertLess(controller.drift_threshold, 0.5)

        captured_messages = []

        def fake_engine(messages):
            captured_messages.append(messages)
            return f"Reply to: {messages[-1]['content']}"

        fake_engine.accepts_messages = True

        # Run 10 turns so the first 2 turns are evicted from the 8-turn active window
        for i in range(1, 11):
            if i == 1:
                prompt = "Remember the secret code xylophone_mutex for our deployment."
            elif i == 10:
                prompt = "What was the secret code xylophone_mutex for?"
            else:
                prompt = f"Casual check-in number {i} about our ongoing project."
            controller.process_turn(prompt, fake_engine)

        self.assertEqual(len(controller.active_window), 8)

        # Re-open a fresh controller pointing to the same SQLite DB to verify disk persistence
        controller._warehouse.close()
        reloaded = local_chat.build_controller(
            max_context_tokens=1764,
            db_path=self.db_path,
            use_local_embeddings=True,
        )
        pointer = reloaded.extract_semantic_pointer(
            "Tell me about xylophone_mutex deployment", "turn_00011"
        )
        hits = reloaded.retrieve_relevant_history(pointer)
        self.assertGreaterEqual(len(hits), 1)
        self.assertTrue(
            any("xylophone_mutex" in bundle.user_input for bundle in hits),
            "Archived turn with xylophone_mutex should be retrieved from SQLite",
        )
        reloaded._warehouse.close()

    def test_make_llm_engine_sends_structured_user_and_assistant_roles(self) -> None:
        controller = local_chat.build_controller(
            max_context_tokens=1764,
            db_path=self.db_path,
            use_local_embeddings=True,
        )
        seen_payloads = []

        class FakeResponse:
            def __init__(self, reply_text: str) -> None:
                self._body = json.dumps(
                    {"choices": [{"message": {"content": reply_text}}]}
                ).encode("utf-8")

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        def fake_urlopen(req, timeout=120.0):
            payload = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(payload)
            return FakeResponse(f"Ack #{len(seen_payloads)}")

        engine = local_chat.make_llm_engine(
            api_url="http://localhost:8000/v1/chat/completions",
            model="test-model",
        )
        self.assertTrue(getattr(engine, "accepts_messages", False))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            controller.process_turn("First user message", engine)
            controller.process_turn("Second user message", engine)

        controller._warehouse.close()

        second_messages = seen_payloads[1]["messages"]
        roles = [msg["role"] for msg in second_messages]
        self.assertEqual(roles[0], "system")
        self.assertEqual(roles[-3:], ["user", "assistant", "user"])
        self.assertEqual(second_messages[-3]["content"], "First user message")
        self.assertEqual(second_messages[-2]["content"], "Ack #1")
        self.assertEqual(second_messages[-1]["content"], "Second user message")

    def test_default_front_room_controller_window_is_8(self) -> None:
        controller = FrontRoomController(use_local_embeddings=True)
        self.assertEqual(controller.active_window_size, 8)
        self.assertEqual(controller.drift_threshold, 0.25)


if __name__ == "__main__":
    unittest.main()
