"""Measure real concurrent Chat API requests, including queueing and streaming.

Token counts come from usage. Content chunks are not counted as tokens: MTP and
UTF-8 decoding can put multiple tokens into a single event. Aggregate throughput
uses the whole round's wall time and must not be reported as GPU-only decode TPS.
"""

from itertools import pairwise
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time
import urllib.error
import urllib.request
import contextlib


class RequestError(ValueError):
    """Keep overload outcomes typed; callers own bounded retries and backoff."""

    def __init__(self, error, status=200, *, started=False, retry_after=None):
        super().__init__(error)
        self.error = error
        self.status = status
        self.code = error.get("code")
        self.retryable = not started and error.get("retryable", status in (408, 429, 503))
        try:
            delay = float(error.get("retry_after_ms", 1000)) / 1000
            if retry_after is not None:
                delay = float(retry_after)
            self.retry_after_s = max(0.1, min(delay, 10.0)) if math.isfinite(delay) else 1.0
        except (TypeError, ValueError):
            self.retry_after_s = 1.0


def events(response):
    pending = []
    for raw in response:
        line = raw.decode().rstrip("\r\n")
        if not line and pending:
            yield "\n".join(pending)
            pending = []
        elif line.startswith("data:"):
            pending.append(line[5:].lstrip())
    if pending:
        raise ValueError("Unterminated SSE event")


def auth_headers():
    headers = {"Content-Type": "application/json"}
    if os.getenv("ORINFER_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["ORINFER_API_KEY"]
    return headers


def health_snapshot(base_url, timeout_s=5):
    url = base_url.rstrip("/").removesuffix("/v1") + "/health"
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        return json.load(response)


def request(
    base_url, body, barrier=None, *, on_content=None, collect_arrivals=False, timeout_s=1800
):
    headers = auth_headers()
    payload = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    if barrier:
        barrier.wait(timeout=30)
    start = time.perf_counter()
    usage, finish, done = None, None, False
    arrivals, content, reasoning = [], [], []
    first_content, first_reasoning = None, None
    try:
        response = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as error:
        with error:
            raw = error.read()
        try:
            details = json.loads(raw)["error"]
        except (ValueError, KeyError, TypeError):
            details = {"message": raw.decode(errors="replace")}
        raise RequestError(
            details, error.code, retry_after=error.headers.get("Retry-After")
        ) from error
    with response:
        for event in events(response):
            at = time.perf_counter() - start
            if event == "[DONE]":
                done = True
                break
            value = json.loads(event)
            if value.get("error"):
                raise RequestError(value["error"], started=bool(arrivals))
            usage = value.get("usage") or usage
            for choice in value.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") and first_content is None:
                    first_content = at
                if delta.get("reasoning_content") and first_reasoning is None:
                    first_reasoning = at
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                ):
                    arrivals.append(at)
                    if on_content is not None:
                        on_content(at)
                content.append(delta.get("content", ""))
                reasoning.append(delta.get("reasoning_content", ""))
                finish = choice.get("finish_reason") or finish
    if not done or not usage or not finish:
        raise ValueError("Incomplete stream or missing usage")
    gaps = [b - a for a, b in pairwise(arrivals)]
    result = dict(
        usage=usage,
        finish_reason=finish,
        content="".join(content),
        reasoning="".join(reasoning),
        ttft_s=arrivals[0] if arrivals else None,
        wall_s=time.perf_counter() - start,
        chunk_gap_p50_s=statistics.median(gaps) if gaps else None,
        chunk_gap_max_s=max(gaps) if gaps else None,
    )
    if collect_arrivals:
        result.update(
            started_monotonic_s=start,
            arrivals_s=arrivals,
            first_content_s=first_content,
            first_reasoning_s=first_reasoning,
        )
    return result


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, math.ceil(len(values) * fraction) - 1))]


def counter_delta(before, after):
    """Differences of cumulative counters, including nested graph/histogram data."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    out = {}
    for key in before.keys() | after.keys():
        a, b = before.get(key, 0), after.get(key, 0)
        if isinstance(b, dict):
            out[key] = counter_delta(a if isinstance(a, dict) else {}, b)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if key.startswith(("peak_", "max_")):
                continue  # Cumulative maxima cannot be subtracted per round.
            if b < a:
                raise ValueError("Service counters reset during the benchmark")
            out[key] = b - a
    return out


def decode_window(samples, final_prefill, count):
    """Longest full-cohort interval after all prompt tokens were processed."""
    spans, current = [], []
    for sample in [*samples, {}]:
        stats = sample.get("scheduler_statistics") or {}
        valid = (
            final_prefill is not None
            and stats.get("prefill_tokens") == final_prefill
            and sample.get("active_requests") == count
            and sample.get("queued_requests") == 0
            and "observed_at_s" in sample
            and "decode_tokens" in stats
        )
        if valid:
            current.append(sample)
        elif current:
            if len(current) >= 2:
                spans.append(current)
            current = []
    if not spans:
        return None
    span = max(spans, key=lambda s: s[-1]["observed_at_s"] - s[0]["observed_at_s"])
    duration = span[-1]["observed_at_s"] - span[0]["observed_at_s"]
    tokens = (
        span[-1]["scheduler_statistics"]["decode_tokens"]
        - span[0]["scheduler_statistics"]["decode_tokens"]
    )
    if duration < 0.2 or tokens <= 0:
        return None
    return dict(wall_s=duration, committed_tokens=tokens, committed_tps=tokens / duration)


def run_round(base_url, cases, count):
    barrier = threading.Barrier(count)
    stop = threading.Event()
    samples = []
    before = health_snapshot(base_url, timeout_s=2)

    def monitor():
        while not stop.is_set():
            with contextlib.suppress(OSError, ValueError):
                samples.append(
                    dict(health_snapshot(base_url, timeout_s=2), observed_at_s=time.perf_counter())
                )
            stop.wait(0.1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = [
                pool.submit(request, base_url, cases[i % len(cases)]["request"], barrier)
                for i in range(count)
            ]
            rows = [future.result() for future in futures]
        wall = time.perf_counter() - start
    finally:
        stop.set()
        thread.join(timeout=2)
    after = health_snapshot(base_url, timeout_s=2)
    output = sum(row["usage"]["completion_tokens"] for row in rows)
    prompt = sum(row["usage"]["prompt_tokens"] for row in rows)
    cached = sum(
        row["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) for row in rows
    )
    ttft = [row["ttft_s"] for row in rows if row["ttft_s"] is not None]
    return dict(
        concurrency=count,
        wall_s=wall,
        committed_output_tokens=output,
        committed_output_tps=output / wall,
        prompt_tokens=prompt,
        cached_tokens=cached,
        observed_peak_active=max((s.get("active_requests", 0) for s in samples), default=None),
        observed_peak_queued=max((s.get("queued_requests", 0) for s in samples), default=None),
        full_cohort_decode=decode_window(
            samples, (after.get("scheduler_statistics") or {}).get("prefill_tokens"), count
        ),
        scheduler_first=before.get("scheduler_statistics"),
        scheduler_last=after.get("scheduler_statistics"),
        scheduler_delta=counter_delta(
            before.get("scheduler_statistics"), after.get("scheduler_statistics")
        ),
        admission_first=before.get("admission_statistics"),
        admission_last=after.get("admission_statistics"),
        admission_delta=counter_delta(
            before.get("admission_statistics"), after.get("admission_statistics")
        ),
        ttft_p50_s=percentile(ttft, 0.5) if ttft else None,
        ttft_p95_s=percentile(ttft, 0.95) if ttft else None,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests",
        type=Path,
        required=True,
        help="JSON {cases:[{id,request:OpenAI Chat request}]}",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 128])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.repetitions < 1
        or any(n < 1 or n > 128 for n in args.concurrency)
    ):
        parser.error("Require a fresh output, positive repetitions and concurrency 1..128")
    cases = json.loads(args.requests.read_text())["cases"]
    if not cases:
        parser.error("At least one request case is required")
    rows = []
    report = dict(
        scope="Real committed output tokens / round wall time, including queueing, prefill, HTTP and streaming. Chunk gaps are not token ITL.",
        rows=rows,
    )
    for count in args.concurrency:
        for repetition in range(args.repetitions):
            row = run_round(args.base_url, cases, count)
            row["repetition"] = repetition
            rows.append(row)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(
                count, repetition, round(row["committed_output_tps"], 3), "output TPS", flush=True
            )


if __name__ == "__main__":
    main()
