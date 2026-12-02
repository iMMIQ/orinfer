"""Shared Chat Completions HTTP, SSE, and multimodal part helpers for vision checks."""

import base64
import io
import json
import urllib.error
import urllib.request

from tools.bench.concurrency import auth_headers


def text_part(value):
    return {"type": "text", "text": value}


def image_bytes_part(payload, mime="image/png"):
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(payload).decode()},
    }


def image_part(image, fmt="PNG", mime="image/png"):
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return image_bytes_part(buf.getvalue(), mime=mime)


def chat_request(base_url, body):
    return urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(body).encode(),
        headers=auth_headers(),
    )


def chat_post(base_url, body, *, timeout_s=300, allow_error=False):
    req = chat_request(base_url, body)
    if not allow_error:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            return json.load(response)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def iter_sse_chunks(base_url, body, *, timeout_s=300):
    """Yield parsed JSON SSE payloads and require a terminal `[DONE]` marker."""
    req = chat_request(base_url, body)
    done = False
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].decode().strip()
            if payload == "[DONE]":
                done = True
                break
            yield json.loads(payload)
    if not done:
        raise AssertionError("SSE stream ended before [DONE]")
