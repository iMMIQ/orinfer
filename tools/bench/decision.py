"""Measure complete /v1/systemone decision HTTP requests against a frozen workload.

Supports deterministic workload generation, single-request latency sweeps,
closed-loop concurrency sweeps (text + multimodal), and strict token-exact
comparison with probability parity checks against vLLM or prior native baselines.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import time
import urllib.error
import urllib.request


def _make_procedural_image(width: int, height: int, fmt: str, seed: int) -> str:
    """Create a deterministic textured image (non-trivial entropy) as a data URL."""
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    for _ in range(180):
        x0 = rng.randint(0, width - 1)
        y0 = rng.randint(0, height - 1)
        x1 = min(width - 1, x0 + rng.randint(16, max(24, width // 6)))
        y1 = min(height - 1, y0 + rng.randint(16, max(24, height // 6)))
        color = (rng.randint(20, 235), rng.randint(20, 235), rng.randint(20, 235))
        draw.rectangle([x0, y0, x1, y1], fill=color, outline=(30, 30, 30))
    for i in range(0, height, max(20, height // 24)):
        draw.line([(16, i), (width - 16, i)], fill=(60, 70, 90), width=2)
    buf = io.BytesIO()
    if fmt == "jpeg":
        img.save(buf, format="JPEG", quality=88)
        mime = "image/jpeg"
    elif fmt == "png":
        img.save(buf, format="PNG", compress_level=6)
        mime = "image/png"
    else:
        raise ValueError(f"Unsupported image format: {fmt}")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _ticket_questions(count: int) -> dict[str, dict]:
    templates = [
        (
            "route",
            {
                "type": "choice",
                "instructions": "Which team should handle this support ticket?",
                "criteria": {
                    "returns": "Refunds, replacements, and damaged deliveries",
                    "billing": "Payments, invoices, charges, and tax receipts",
                    "technical": "Hardware defects, setup, firmware, and troubleshooting",
                    "shipping": "Carrier tracking, customs holds, and delivery address edits",
                },
            },
        ),
        (
            "has_receipt",
            {
                "type": "noul",
                "instructions": "Does the customer provide or reference a valid purchase receipt or order number?",
            },
        ),
        (
            "urgency",
            {
                "type": "score",
                "instructions": "How urgent is this customer request?",
                "criteria": [
                    "Low / routine inquiry",
                    "Medium / within 48 hours",
                    "High / needs action today",
                ],
            },
        ),
        (
            "sentiment",
            {
                "type": "choice",
                "instructions": "What is the customer's tone?",
                "criteria": {
                    "calm": "Neutral, polite, or matter-of-fact",
                    "frustrated": "Annoyed or disappointed but constructive",
                    "escalated": "Angry, threatening chargeback or public complaint",
                },
            },
        ),
        (
            "needs_human",
            {
                "type": "noul",
                "instructions": "Does resolving this issue require human approval rather than automated self-service?",
            },
        ),
        (
            "warranty_eligible",
            {
                "type": "noul",
                "instructions": "Is the reported defect likely covered under standard warranty or transit damage policy?",
            },
        ),
        (
            "refund_vs_replace",
            {
                "type": "choice",
                "instructions": "What resolution does the customer prefer?",
                "criteria": {
                    "replace": "Send a replacement item",
                    "refund": "Issue a full or partial refund",
                    "repair": "Repair or provide spare parts",
                    "unspecified": "No explicit preference stated",
                },
            },
        ),
        (
            "completeness",
            {
                "type": "score",
                "instructions": "How complete is the information provided to take action immediately?",
                "criteria": ["Missing critical details", "Partially complete", "Ready to process"],
            },
        ),
    ]
    out: dict[str, dict] = {}
    for idx in range(count):
        base_name, spec = templates[idx % len(templates)]
        name = base_name if idx < len(templates) else f"{base_name}_{idx // len(templates) + 1}"
        out[name] = dict(spec)
    return out


def generate_workload(seed: int = 20261002) -> dict:
    short_state = (
        "User message: Can you check why my Docker container gets connection refused on port 8089?"
    )
    ticket_para = (
        "Customer ticket #88412: Yesterday my order #ORD-2026-9941 arrived with the outer shipping box "
        "crushed on one corner and the countertop blender pitcher cracked near the base. I attached the "
        "printed receipt showing purchase date 2026-12-09 paid by Visa card ending in 4821 for $129.99. "
        "The motor unit powers on cleanly and the lid seal is intact, so I only need a replacement unit "
        "or replacement pitcher shipped to the same address before this weekend if possible. Please let "
        "me know whether I need to return the damaged pitcher first or if prepaid return postage is "
        "provided automatically. Thank you for looking into this quickly."
    )
    ticket_state = " ".join([ticket_para] * 2)
    long_block = (
        "Service incident log entry: worker node orin-edge-04 reported elevated queue latency while "
        "processing concurrent multimodal classification requests over HTTP keep-alive connections. "
        "Memory telemetry showed stable unified RAM usage with zero OOM kills and nominal thermals. "
        "Operators verified TLS certificates, reverse proxy timeouts, upstream retry budgets, and "
        "database connection pool saturation across regional gateways without finding packet loss. "
    )
    state_4k = " ".join(f"[Section {i:03d}] {long_block}" for i in range(47))
    state_8k = " ".join(f"[Section {i:03d}] {long_block}" for i in range(94))

    img_05mp_jpg = _make_procedural_image(800, 640, "jpeg", seed + 1)
    img_16mp_jpg = _make_procedural_image(1456, 1092, "jpeg", seed + 2)
    img_16mp_png = _make_procedural_image(1456, 1092, "png", seed + 3)

    img_questions_2 = {
        "image_kind": {
            "type": "choice",
            "instructions": "What kind of visual content does this image show?",
            "criteria": {
                "diagram": "Synthetic geometric blocks, grid lines, or UI layout",
                "photo": "Natural real-world photograph",
                "receipt": "Printed invoice, bill, or store receipt",
                "meme": "Humorous sticker or captioned meme",
            },
        },
        "is_safe": {
            "type": "noul",
            "instructions": "Is this image completely safe for general workplace display?",
        },
    }
    img_questions_8 = _ticket_questions(8)

    cases = [
        {
            "id": "T-1Q-short",
            "category": "text_short",
            "request": {
                "state": short_state,
                "questions": {
                    "is_technical": {
                        "type": "noul",
                        "instructions": "Is this a genuine technical troubleshooting question?",
                    }
                },
            },
        },
        {
            "id": "T-8Q-short",
            "category": "text_short_multi_q",
            "request": {"state": short_state, "questions": _ticket_questions(8)},
        },
        {
            "id": "T-1Q-ticket",
            "category": "text_ticket",
            "request": {"state": ticket_state, "questions": _ticket_questions(1)},
        },
        {
            "id": "T-8Q-ticket",
            "category": "text_ticket_multi_q",
            "request": {"state": ticket_state, "questions": _ticket_questions(8)},
        },
        {
            "id": "T-16Q-ticket",
            "category": "text_ticket_multi_q",
            "request": {"state": ticket_state, "questions": _ticket_questions(16)},
        },
        {
            "id": "T-4K-1Q",
            "category": "text_long",
            "request": {"state": state_4k, "questions": _ticket_questions(1)},
        },
        {
            "id": "T-8K-1Q",
            "category": "text_long",
            "request": {"state": state_8k, "questions": _ticket_questions(1)},
        },
        {
            "id": "MM-0.5MP-2Q",
            "category": "image",
            "request": {
                "state": "Inspect the attached image from a chat channel and answer the questions.",
                "images": [img_05mp_jpg],
                "questions": img_questions_2,
            },
        },
        {
            "id": "MM-1.6MP-1Q",
            "category": "image",
            "request": {
                "state": ticket_para,
                "images": [img_16mp_jpg],
                "questions": _ticket_questions(1),
            },
        },
        {
            "id": "MM-1.6MP-8Q",
            "category": "image",
            "request": {
                "state": ticket_para,
                "images": [img_16mp_jpg],
                "questions": img_questions_8,
            },
        },
        {
            "id": "MM-1.6MP-1Q-png",
            "category": "image",
            "request": {
                "state": ticket_para,
                "images": [img_16mp_png],
                "questions": _ticket_questions(1),
            },
        },
    ]

    return {
        "schema_version": 1,
        "seed": seed,
        "endpoint": "/v1/systemone",
        "cases": cases,
    }


def validate_response(request_body: dict, response: dict) -> tuple[int, dict]:
    """Validate complete /v1/systemone response structure and return (input_tokens, answers)."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Decision response missing usage object")
    tokens = usage.get("input_tokens")
    if type(tokens) is not int or tokens < 1:
        raise ValueError(
            f"Decision response requires positive integer input_tokens, got {tokens!r}"
        )
    answers = response.get("answers")
    expected_questions = request_body["questions"]
    if not isinstance(answers, dict) or set(answers.keys()) != set(expected_questions.keys()):
        raise ValueError("Decision response answers do not match requested questions")
    for qname, qspec in expected_questions.items():
        ans = answers[qname]
        qtype = qspec["type"]
        if ans.get("type") != qtype:
            raise ValueError(
                f"Question '{qname}' returned type {ans.get('type')!r}, expected {qtype!r}"
            )
        if qtype == "noul":
            val = ans.get("noul")
            if not isinstance(val, (int, float)) or not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"Question '{qname}' invalid noul probability: {val!r}")
        elif qtype == "choice":
            probs = ans.get("probabilities")
            criteria = qspec["criteria"]
            if not isinstance(probs, dict) or set(probs.keys()) != set(criteria.keys()):
                raise ValueError(f"Question '{qname}' probability keys mismatch")
            total = 0.0
            for k, p in probs.items():
                if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
                    raise ValueError(f"Question '{qname}' option '{k}' invalid prob: {p!r}")
                total += float(p)
            if abs(total - 1.0) > 1e-3:
                raise ValueError(f"Question '{qname}' probabilities do not sum to 1: {total}")
            if ans.get("choice") not in criteria:
                raise ValueError(
                    f"Question '{qname}' returned unknown choice {ans.get('choice')!r}"
                )
        elif qtype == "score":
            levels = qspec["criteria"]
            score = ans.get("score")
            if (
                not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not -1e-6 <= score <= len(levels) - 1 + 1e-6
            ):
                raise ValueError(f"Question '{qname}' invalid score: {score!r}")
            probs = ans.get("probabilities")
            if not isinstance(probs, dict) or len(probs) != len(levels):
                raise ValueError(f"Question '{qname}' score probabilities length mismatch")
            total = sum(float(v) for v in probs.values())
            if abs(total - 1.0) > 1e-3:
                raise ValueError(f"Question '{qname}' score probabilities sum={total}")
        else:
            raise ValueError(f"Unsupported question type: {qtype}")
    return tokens, answers


def _mutate_fresh_images(body: dict, salt: int) -> dict:
    """Append a harmless unique JPEG/PNG comment or trailing byte to bypass cross-request image cache."""
    if not body.get("images"):
        return body
    updated = dict(body)
    new_images = []
    for idx, url in enumerate(body["images"]):
        if not isinstance(url, str) or ";base64," not in url:
            new_images.append(url)
            continue
        head, payload = url.split(",", 1)
        raw = base64.b64decode(payload)
        tag = f"bench-{salt}-{idx}".encode("ascii")
        if (
            "image/jpeg" in head.lower()
            and raw.startswith(b"\xff\xd8")
            and raw.endswith(b"\xff\xd9")
        ):
            # Insert a valid JPEG COM (0xFFFE) segment right before EOI so pixels stay bit-identical.
            seg_len = len(tag) + 2
            com = b"\xff\xfe" + seg_len.to_bytes(2, "big") + tag
            raw = raw[:-2] + com + b"\xff\xd9"
        elif "image/png" in head.lower() and len(raw) > 12:
            # Append a harmless tEXt ancillary chunk before IEND (pixels remain bit-identical).
            import zlib

            iend_pos = raw.rfind(b"IEND")
            if iend_pos >= 4:
                chunk_data = b"bench\x00" + tag
                crc = zlib.crc32(b"tEXt" + chunk_data) & 0xFFFFFFFF
                chunk = (
                    len(chunk_data).to_bytes(4, "big")
                    + b"tEXt"
                    + chunk_data
                    + crc.to_bytes(4, "big")
                )
                raw = raw[: iend_pos - 4] + chunk + raw[iend_pos - 4 :]
        new_images.append(f"{head},{base64.b64encode(raw).decode('ascii')}")
    updated["images"] = new_images
    return updated


def _post_json(url: str, wire: bytes, timeout: float) -> tuple[dict, float]:
    started = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=wire,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    parsed = json.loads(payload)
    elapsed = time.perf_counter() - started
    return parsed, elapsed


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


def measure_concurrency(
    endpoint: str,
    model: str,
    case: dict,
    concurrency_levels: list[int],
    duration_s: float,
    timeout: float,
    *,
    fresh_images: bool = True,
) -> list[dict]:
    results = []
    qcount = len(case["request"]["questions"])
    for clients in concurrency_levels:
        base_body = dict(case["request"], model=model)
        # Warmup burst at target concurrency
        warm_wires = [
            json.dumps(
                _mutate_fresh_images(base_body, 100000 + i) if fresh_images else base_body,
                ensure_ascii=False,
            ).encode("utf-8")
            for i in range(clients)
        ]

        def _call(wire: bytes) -> tuple[float, int]:
            resp, elapsed = _post_json(endpoint, wire, timeout)
            toks, _ = validate_response(base_body, resp)
            return elapsed, toks

        with ThreadPoolExecutor(max_workers=clients) as pool:
            futs = [pool.submit(_call, w) for w in warm_wires]
            for f in futs:
                f.result()

        # Pre-generate fresh wires if image case
        pool_size = max(clients * 4, 32)
        wires = [
            json.dumps(
                _mutate_fresh_images(base_body, clients * 10000 + i) if fresh_images else base_body,
                ensure_ascii=False,
            ).encode("utf-8")
            for i in range(pool_size)
        ]

        latencies: list[float] = []
        total_tokens = 0
        errors = 0
        status_counts: dict[str, int] = {}
        start = time.perf_counter()
        stop_at = start + duration_s

        def _worker(worker_id: int) -> tuple[list[float], int, int, dict[str, int]]:
            local_lats: list[float] = []
            local_toks = 0
            local_errs = 0
            local_status: dict[str, int] = {}
            step = 0
            while time.perf_counter() < stop_at:
                wire = wires[(worker_id + step * clients) % len(wires)]
                step += 1
                try:
                    elapsed, toks = _call(wire)
                    local_lats.append(elapsed)
                    local_toks += toks
                    local_status["200"] = local_status.get("200", 0) + 1
                except urllib.error.HTTPError as err:
                    local_errs += 1
                    code = str(err.code)
                    local_status[code] = local_status.get(code, 0) + 1
                except Exception:
                    local_errs += 1
                    local_status["err"] = local_status.get("err", 0) + 1
            return local_lats, local_toks, local_errs, local_status

        with ThreadPoolExecutor(max_workers=clients) as pool:
            for lats, toks, errs, sc in pool.map(_worker, range(clients)):
                latencies.extend(lats)
                total_tokens += toks
                errors += errs
                for k, v in sc.items():
                    status_counts[k] = status_counts.get(k, 0) + v

        wall = time.perf_counter() - start
        completed = len(latencies)
        rec = {
            "case_id": case["id"],
            "concurrency": clients,
            "wall_s": wall,
            "completed": completed,
            "errors": errors,
            "status_counts": status_counts,
            "req_per_s": completed / wall if wall > 0 else 0.0,
            "questions_per_s": (completed * qcount) / wall if wall > 0 else 0.0,
            "tokens_per_s": total_tokens / wall if wall > 0 else 0.0,
            "p50_ms": _percentile(latencies, 0.50) * 1000.0,
            "p95_ms": _percentile(latencies, 0.95) * 1000.0,
            "p99_ms": _percentile(latencies, 0.99) * 1000.0,
        }
        results.append(rec)
        print(
            f"CONC {case['id']:14s} C={clients:2d}: "
            f"{rec['req_per_s']:6.2f} req/s | {rec['tokens_per_s']:7.1f} tok/s | "
            f"p50={rec['p50_ms']:6.1f}ms p95={rec['p95_ms']:6.1f}ms p99={rec['p99_ms']:6.1f}ms "
            f"err={errors}",
            flush=True,
        )
    return results


def measure(args: argparse.Namespace) -> dict:
    raw = args.requests.read_bytes()
    workload = json.loads(raw)
    cases = workload["cases"]
    if args.cases:
        want = set(args.cases)
        cases = [c for c in cases if c["id"] in want]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Workload requires nonempty, unique case IDs")
    if args.warmups < 1 or args.repetitions < 3:
        raise ValueError("Use at least 1 warmup and 3 measured repetitions")

    endpoint = args.url.rstrip("/") + workload.get("endpoint", "/v1/systemone")
    identity = (
        json.loads(args.identity.read_text())
        if args.identity
        else {"backend": args.backend, "model": args.model}
    )
    report: dict = {
        "task": "decision",
        "backend": args.backend,
        "model": args.model,
        "requests_sha256": hashlib.sha256(raw).hexdigest(),
        "identity": identity,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "fresh_images": not args.reuse_image_bytes,
        "cases": [],
        "concurrency": [],
    }

    for c_idx, case in enumerate(cases):
        base_body = dict(case["request"], model=args.model)
        durations: list[float] = []
        tokens: int | None = None
        last_answers: dict = {}
        for it in range(args.warmups + args.repetitions):
            body = (
                _mutate_fresh_images(base_body, c_idx * 1000 + it)
                if not args.reuse_image_bytes
                else base_body
            )
            wire = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp, elapsed = _post_json(endpoint, wire, args.timeout)
            actual_tokens, answers = validate_response(base_body, resp)
            if tokens is not None and actual_tokens != tokens:
                raise ValueError(
                    f"Repeated decision requests changed input_tokens for {case['id']}: {tokens} vs {actual_tokens}"
                )
            tokens = actual_tokens
            last_answers = answers
            if it >= args.warmups:
                durations.append(elapsed)
        median_s = statistics.median(durations)
        p90_s = _percentile(durations, 0.90)
        qcount = len(base_body["questions"])
        assert tokens is not None
        rec = {
            "id": case["id"],
            "category": case.get("category", "unknown"),
            "questions": qcount,
            "input_tokens": tokens,
            "durations_s": durations,
            "median_s": median_s,
            "p90_s": p90_s,
            "req_per_s": 1.0 / median_s,
            "questions_per_s": qcount / median_s,
            "tokens_per_s": tokens / median_s,
            "answers": last_answers,
        }
        report["cases"].append(rec)
        print(
            f"CASE {case['id']:16s} Q={qcount:2d} toks={tokens:5d}: "
            f"p50={median_s * 1000:7.2f}ms p90={p90_s * 1000:7.2f}ms | {rec['tokens_per_s']:7.1f} tok/s",
            flush=True,
        )

    if args.concurrency:
        conc_ids = set(args.concurrency_cases or ["T-1Q-short", "T-1Q-ticket"])
        for case in cases:
            if case["id"] in conc_ids:
                report["concurrency"].extend(
                    measure_concurrency(
                        endpoint,
                        args.model,
                        case,
                        args.concurrency,
                        args.duration,
                        args.timeout,
                        fresh_images=not args.reuse_image_bytes,
                    )
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def compare_answers(ref_answers: dict, got_answers: dict) -> dict:
    """Compare calibrated probabilities and argmax decisions across all questions in a case."""
    if set(ref_answers.keys()) != set(got_answers.keys()):
        raise ValueError("Answer question keys differ between baseline and candidate")
    prob_diffs: list[float] = []
    score_diffs: list[float] = []
    decision_matches = 0
    decision_total = 0
    non_tie_matches = 0
    non_tie_total = 0
    for qname, want in ref_answers.items():
        got = got_answers[qname]
        qtype = want["type"]
        if got["type"] != qtype:
            raise ValueError(f"Question '{qname}' type mismatch: {want['type']} vs {got['type']}")
        if qtype == "noul":
            wp, gp = float(want["noul"]), float(got["noul"])
            prob_diffs.append(abs(gp - wp))
            decision_total += 1
            if (gp >= 0.5) == (wp >= 0.5):
                decision_matches += 1
            if abs(wp - 0.5) > 0.05:
                non_tie_total += 1
                if (gp >= 0.5) == (wp >= 0.5):
                    non_tie_matches += 1
        elif qtype == "choice":
            wprobs = want["probabilities"]
            gprobs = got["probabilities"]
            ordered = sorted(wprobs.values(), reverse=True)
            margin = ordered[0] - ordered[1] if len(ordered) >= 2 else 1.0
            for opt, wp in wprobs.items():
                prob_diffs.append(abs(float(gprobs[opt]) - float(wp)))
            decision_total += 1
            if got["choice"] == want["choice"]:
                decision_matches += 1
            if margin > 0.10:
                non_tie_total += 1
                if got["choice"] == want["choice"]:
                    non_tie_matches += 1
        elif qtype == "score":
            wprobs = want["probabilities"]
            gprobs = got["probabilities"]
            for opt, wp in wprobs.items():
                prob_diffs.append(abs(float(gprobs[opt]) - float(wp)))
            denom = max(1, len(wprobs) - 1)
            score_diffs.append(abs(float(got["score"]) - float(want["score"])) / denom)
    return {
        "decision_matches": decision_matches,
        "decision_total": decision_total,
        "non_tie_matches": non_tie_matches,
        "non_tie_total": non_tie_total,
        "prob_mae": statistics.mean(prob_diffs) if prob_diffs else 0.0,
        "max_prob_diff": max(prob_diffs) if prob_diffs else 0.0,
        "score_mae": statistics.mean(score_diffs) if score_diffs else 0.0,
    }


def compare(baseline: dict, candidate: dict) -> dict:
    if (
        baseline.get("task") != "decision"
        or candidate.get("task") != "decision"
        or baseline["requests_sha256"] != candidate["requests_sha256"]
    ):
        raise ValueError("Compare the same decision task and exact frozen workload")
    base = {c["id"]: c for c in baseline["cases"]}
    other = {c["id"]: c for c in candidate["cases"]}
    if base.keys() != other.keys():
        raise ValueError("Benchmark case coverage differs")

    comparisons = []
    all_prob_mae: list[float] = []
    max_prob_diff = 0.0
    dec_ok = 0
    dec_tot = 0
    nt_ok = 0
    nt_tot = 0

    for cid, before in base.items():
        after = other[cid]
        if before["questions"] != after["questions"]:
            raise ValueError(f"Question count differs for {cid}")
        if before["input_tokens"] != after["input_tokens"]:
            raise ValueError(
                f"Input token count differs for {cid}: {before['input_tokens']} vs {after['input_tokens']}; "
                "align templates and image resizing before comparing"
            )
        speedup = before["median_s"] / after["median_s"]
        quality = compare_answers(before["answers"], after["answers"])
        all_prob_mae.append(quality["prob_mae"])
        max_prob_diff = max(max_prob_diff, quality["max_prob_diff"])
        dec_ok += quality["decision_matches"]
        dec_tot += quality["decision_total"]
        nt_ok += quality["non_tie_matches"]
        nt_tot += quality["non_tie_total"]
        comparisons.append(
            {
                "id": cid,
                "category": before.get("category", "unknown"),
                "questions": before["questions"],
                "input_tokens": before["input_tokens"],
                "baseline_ms": before["median_s"] * 1000.0,
                "candidate_ms": after["median_s"] * 1000.0,
                "speedup": speedup,
                "candidate_tokens_per_s": after["tokens_per_s"],
                "quality": quality,
            }
        )

    conc_base = {(c["case_id"], c["concurrency"]): c for c in baseline.get("concurrency", [])}
    conc_cand = {(c["case_id"], c["concurrency"]): c for c in candidate.get("concurrency", [])}
    conc_cmp = []
    for key in sorted(conc_base.keys() & conc_cand.keys()):
        b, a = conc_base[key], conc_cand[key]
        conc_cmp.append(
            {
                "case_id": key[0],
                "concurrency": key[1],
                "baseline_req_per_s": b["req_per_s"],
                "candidate_req_per_s": a["req_per_s"],
                "qps_speedup": a["req_per_s"] / b["req_per_s"] if b["req_per_s"] > 0 else 0.0,
                "baseline_p99_ms": b["p99_ms"],
                "candidate_p99_ms": a["p99_ms"],
                "candidate_tokens_per_s": a["tokens_per_s"],
                "candidate_errors": a["errors"],
            }
        )

    return {
        "task": "decision",
        "baseline_identity": baseline.get("identity", {}),
        "candidate_identity": candidate.get("identity", {}),
        "requests_sha256": baseline["requests_sha256"],
        "cases": comparisons,
        "concurrency": conc_cmp,
        "geometric_mean_speedup": math.exp(
            statistics.mean(math.log(c["speedup"]) for c in comparisons)
        ),
        "suite_speedup": sum(c["median_s"] for c in base.values())
        / sum(c["median_s"] for c in other.values()),
        "quality_summary": {
            "decision_matches": dec_ok,
            "decision_total": dec_tot,
            "decision_agreement": dec_ok / dec_tot if dec_tot else 1.0,
            "non_tie_matches": nt_ok,
            "non_tie_total": nt_tot,
            "non_tie_agreement": nt_ok / nt_tot if nt_tot else 1.0,
            "mean_case_prob_mae": statistics.mean(all_prob_mae) if all_prob_mae else 0.0,
            "max_prob_diff": max_prob_diff,
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true", help="Generate frozen workload JSON")
    p.add_argument("--compare", nargs=2, type=Path, help="Compare baseline and candidate JSON")
    p.add_argument("--seed", type=int, default=20261002)
    p.add_argument("--backend", choices=["vllm", "vllm-sr", "orinfer"])
    p.add_argument("--url")
    p.add_argument("--model", default="vllm-d3-mini")
    p.add_argument("--requests", type=Path)
    p.add_argument("--identity", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--cases", nargs="*", help="Optional subset of case IDs to run")
    p.add_argument(
        "--concurrency", nargs="*", type=int, help="Concurrency levels for closed-loop QPS"
    )
    p.add_argument("--concurrency-cases", nargs="*", help="Case IDs for concurrency sweep")
    p.add_argument("--duration", type=float, default=12.0, help="Seconds per concurrency level")
    p.add_argument(
        "--reuse-image-bytes",
        action="store_true",
        help="Keep identical image bytes (tests image cache)",
    )
    args = p.parse_args()

    if args.generate:
        workload = generate_workload(seed=args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(workload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Generated {len(workload['cases'])} decision cases -> {args.output}")
        return

    if args.compare:
        result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in args.compare))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"COMPARE geomean={result['geometric_mean_speedup']:.3f}x "
            f"suite={result['suite_speedup']:.3f}x "
            f"decision={result['quality_summary']['decision_matches']}/{result['quality_summary']['decision_total']} "
            f"prob_mae={result['quality_summary']['mean_case_prob_mae']:.6f} "
            f"max_diff={result['quality_summary']['max_prob_diff']:.6f}"
        )
        return

    if any(getattr(args, name) is None for name in ("backend", "url", "requests")):
        p.error("Measurement requires --backend, --url, and --requests")
    measure(args)


if __name__ == "__main__":
    main()
