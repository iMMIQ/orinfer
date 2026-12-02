"""CPU tests for shared vision Chat API client helpers."""

import io
import json
import os
import unittest
from unittest.mock import patch
import urllib.error

from tools.bench.concurrency import auth_headers, health_snapshot
from tools.vision.client import chat_post, image_bytes_part, iter_sse_chunks, text_part


class _Response(io.BytesIO):
    def __init__(self, payload, status=200):
        super().__init__(payload)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class VisionClientTests(unittest.TestCase):
    def test_auth_headers_and_parts(self):
        with patch.dict(os.environ, {"ORINFER_API_KEY": "secret"}, clear=False):
            self.assertEqual(
                auth_headers(),
                {"Content-Type": "application/json", "Authorization": "Bearer secret"},
            )
        self.assertEqual(text_part("hi"), {"type": "text", "text": "hi"})
        self.assertEqual(
            image_bytes_part(b"abc", mime="image/webp"),
            {"type": "image_url", "image_url": {"url": "data:image/webp;base64,YWJj"}},
        )

    def test_health_snapshot_strips_v1_suffix(self):
        seen = []

        def fake_open(url, timeout=None):
            seen.append((url, timeout))
            return _Response(b'{"status":"ok"}')

        with patch("urllib.request.urlopen", fake_open):
            self.assertEqual(
                health_snapshot("http://127.0.0.1:8088/v1/", timeout_s=3), {"status": "ok"}
            )
        self.assertEqual(seen, [("http://127.0.0.1:8088/health", 3)])

    def test_chat_post_allow_error_and_sse(self):
        err = urllib.error.HTTPError(
            "http://x/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad"}')
        )
        with patch("urllib.request.urlopen", side_effect=err):
            code, payload = chat_post("http://x/v1", {"model": "m"}, allow_error=True)
        self.assertEqual((code, payload), (400, {"error": "bad"}))

        stream = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        with patch("urllib.request.urlopen", return_value=_Response(stream)):
            chunks = list(iter_sse_chunks("http://x/v1", {"model": "m"}))
        self.assertEqual(chunks, [{"choices": [{"delta": {"content": "ok"}}]}])

        with patch("urllib.request.urlopen", return_value=_Response(b'data: {"id":1}\n\n')):
            with self.assertRaises(AssertionError):
                list(iter_sse_chunks("http://x/v1", {"model": "m"}))
        json.dumps(chunks)


if __name__ == "__main__":
    unittest.main()
