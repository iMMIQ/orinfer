"""Release cooling period boundaries and stale lock-file proof rejection."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from tools.dev.dependencies import (
    MINIMUM_AGE,
    YANK_REPLACEMENT_WAIVERS,
    Registry,
    timestamp,
    verify,
)

UTC = timezone.utc


class DependencyAgeTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 8, 12, tzinfo=UTC)
        self.files = {"Cargo.lock": "frozen lock identity"}
        self.record = dict(
            schema=1,
            minimum_age_days=7,
            files=self.files.copy(),
            releases={"cargo/indirect@1.0.0": dict(published=(self.now - MINIMUM_AGE).isoformat())},
        )

    def test_exactly_seven_days_passes_and_newer_transitive_artifact_fails(self):
        verify(self.record, self.files, self.now)
        changed = deepcopy(self.record)
        changed["releases"]["uv.lock/new-wheel@1.0.0"] = dict(
            published=(self.now - MINIMUM_AGE + timedelta(microseconds=1)).isoformat()
        )
        with self.assertRaisesRegex(ValueError, "not aged 7 days"):
            verify(changed, self.files, self.now)
        waived_name, waived_pub = next(iter(YANK_REPLACEMENT_WAIVERS.items()))
        waived = deepcopy(self.record)
        waived["releases"][waived_name] = dict(published=waived_pub)
        verify(waived, self.files, timestamp(waived_pub) + timedelta(hours=1))
        tampered = deepcopy(self.record)
        tampered["releases"][waived_name] = dict(
            published=(timestamp(waived_pub) + timedelta(seconds=1)).isoformat()
        )
        with self.assertRaisesRegex(ValueError, "not aged 7 days"):
            verify(tampered, self.files, timestamp(waived_pub) + timedelta(hours=2))

    def test_changed_lock_or_manifest_requires_new_publication_proof(self):
        for files in [
            {},
            dict(self.files, **{"Cargo.lock": "new indirect version"}),
            dict(self.files, **{"pyproject.toml": "new build dependency"}),
        ]:
            with self.subTest(files=files), self.assertRaisesRegex(ValueError, "inputs changed"):
                verify(self.record, files, self.now)

    def test_missing_policy_and_timezone_are_rejected(self):
        for field, value in [("schema", 2), ("minimum_age_days", 0), ("releases", {})]:
            invalid = dict(self.record, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(invalid, self.files, self.now)
        with self.assertRaisesRegex(ValueError, "timezone"):
            timestamp("2026-11-01T12:00:00")

    def test_registry_sends_github_token_only_to_github_api_and_fails_fast_on_403(self):
        seen_headers = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _limit):
                return b"{}"

        def fake_urlopen(request, timeout=30):
            seen_headers[request.full_url] = dict(request.header_items())
            return FakeResponse()

        with tempfile.TemporaryDirectory() as tmp:
            registry = Registry(Path(tmp))
            with (
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}, clear=False),
                patch("tools.dev.dependencies.urlopen", side_effect=fake_urlopen),
            ):
                registry.raw("https://api.github.com/repos/example/repo/releases/tags/v1")
                registry.raw("https://pypi.org/pypi/example/1.0/json")
            self.assertEqual(
                seen_headers["https://api.github.com/repos/example/repo/releases/tags/v1"].get(
                    "Authorization"
                ),
                "Bearer test-token",
            )
            self.assertNotIn(
                "Authorization",
                seen_headers["https://pypi.org/pypi/example/1.0/json"],
            )

            attempts = 0

            def fail_403(request, timeout=30):
                nonlocal attempts
                attempts += 1
                raise HTTPError(request.full_url, 403, "rate limit exceeded", {}, io.BytesIO())

            with (
                patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}, clear=False),
                patch("tools.dev.dependencies.urlopen", side_effect=fail_403),
                self.assertRaisesRegex(ValueError, "403"),
            ):
                registry.raw("https://api.github.com/repos/example/repo/releases/tags/v2")
            self.assertEqual(attempts, 1)
