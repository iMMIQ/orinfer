"""Build a deterministic, eval-disjoint multi-domain calibration corpus for DSv4.1.

Packs tokenized sequences into the exact JSON schema expected by `calibrate_norot.py`:
  {"schema_version": 1, ..., "sequences": [{"id": 0, "domain": "...", "tokens": [...]}, ...]}

Supports either local text/JSONL directories (`--source domain=path`) or streaming public
datasets directly from the Hugging Face Datasets Server (`--fetch-public`), enforcing strict
substring disjointness against repository evaluation/benchmark prompts.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import urllib.parse
import urllib.request

from orinfer_build.common.files import atomic_json, file_hash
from orinfer_build.common.paths import ROOT

# Public Hugging Face Datasets Server slices covering English, Chinese, code, math, and chat.
PUBLIC_SOURCES = (
    # (domain, dataset, config, split, text_extractor_kind, target_seqs)
    ("en_web", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 56),
    ("zh_wiki", "wikimedia/wikipedia", "20231101.zh", "train", "text", 56),
    ("code", "bigcode/the-stack-smol-xl", "default", "train", "content", 64),
    ("math", "openai/gsm8k", "main", "train", "qa", 36),
    ("chat_dsml", "HuggingFaceH4/ultrachat_200k", "default", "train_sft", "messages", 28),
    ("grounding", "wikimedia/wikipedia", "20231101.en", "train", "grounding_wrap", 16),
)

_GROUNDING_TEMPLATES = (
    (
        "<｜User｜>Locate the key elements described in the passage and cite exact bounding boxes "
        "or points.\n{body}\n<｜Assistant｜><think>\nLet me map the referenced entities to "
        "normalized coordinates.\n</think>Found <｜ref｜>{ref1}<｜/ref｜> at "
        "<｜box｜>[[{x1}, {y1}, {x2}, {y2}]]<｜/box｜> and focal anchor "
        "<｜ref｜>{ref2}<｜/ref｜> at <｜point｜>[[{px}, {py}]]<｜/point｜> with contour "
        "<｜polygon｜>[[{x1}, {y1}, {x2}, {y1}, {x2}, {y2}, {x1}, {y2}]]<｜/polygon｜>."
        "<｜end▁of▁sentence｜>"
    ),
    (
        "<｜User｜>Use the available tools in parallel to cross-check these records.\n{body}\n"
        "<｜Assistant｜><think>\nI can issue two read-only lookups in parallel.\n</think>"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="lookup_entity">\n'
        '<｜DSML｜parameter name="query" string="true">{ref1}</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="region" string="false">[{x1}, {y1}, {x2}, {y2}]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        '<｜DSML｜invoke name="verify_span">\n'
        '<｜DSML｜parameter name="label" string="true"><｜ref｜>{ref2}<｜/ref｜> '
        "<｜box｜>[[{x1}, {y1}, {x2}, {y2}]]<｜/box｜></｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    ),
)


def collect_eval_fingerprints(repo_root: Path = ROOT, window: int = 64) -> set[str]:
    """Extract normalized substring fingerprints from repo eval/bench assets for disjointness."""
    fingerprints: set[str] = set()
    for rel in ("tools/eval", "tools/bench", "fixtures"):
        base = repo_root / rel
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in (".json", ".jsonl", ".txt", ".md"):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            compact = " ".join(text.split())
            for off in range(0, max(0, len(compact) - window + 1), window):
                fingerprints.add(compact[off : off + window])
    return fingerprints


def is_disjoint(text: str, fingerprints: set[str], window: int = 64) -> bool:
    """Return True if `text` shares no 64-char normalized window with evaluation assets."""
    if not fingerprints:
        return True
    compact = " ".join(text.split())
    if len(compact) < window:
        return True
    for off in range(0, len(compact) - window + 1, window // 2):
        if compact[off : off + window] in fingerprints:
            return False
    return True


def _extract_row_text(row: dict, kind: str, rng: random.Random) -> str:
    if kind == "text":
        return str(row.get("text", "")).strip()
    if kind == "content":
        return str(row.get("content", "")).strip()
    if kind == "qa":
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        if not q or not a:
            return ""
        return (
            f"<｜User｜>{q}<｜Assistant｜><think>\n{a}\n</think>"
            f"Final answer: {a.splitlines()[-1]}<｜end▁of▁sentence｜>"
        )
    if kind == "messages":
        msgs = row.get("messages") or []
        parts = []
        for m in msgs:
            role = m.get("role", "")
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"<｜User｜>{content}")
            elif role == "assistant":
                parts.append(f"<｜Assistant｜>{content}<｜end▁of▁sentence｜>")
        return "\n".join(parts)
    if kind == "grounding_wrap":
        body = str(row.get("text", "")).strip()
        if len(body) < 200:
            return ""
        words = [w.strip(".,;:()[]{}\"'") for w in body.split() if len(w) >= 4]
        ref1 = words[0] if words else "subject"
        ref2 = words[min(12, len(words) - 1)] if len(words) > 1 else "detail"
        x1 = rng.randint(10, 400)
        y1 = rng.randint(10, 400)
        x2 = rng.randint(x1 + 50, 990)
        y2 = rng.randint(y1 + 50, 990)
        px = (x1 + x2) // 2
        py = (y1 + y2) // 2
        tpl = _GROUNDING_TEMPLATES[rng.randrange(len(_GROUNDING_TEMPLATES))]
        return tpl.format(
            body=body[:2400], ref1=ref1, ref2=ref2, x1=x1, y1=y1, x2=x2, y2=y2, px=px, py=py
        )
    raise ValueError(f"Unknown extractor kind: {kind}")


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    """Fetch a bounded slice of rows from the public Hugging Face Datasets Server."""
    qs = urllib.parse.urlencode(
        dict(dataset=dataset, config=config, split=split, offset=offset, length=length)
    )
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "orinfer-calib-builder/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", [])]


def load_local_texts(path: Path) -> list[str]:
    """Read documents from a `.txt`, `.jsonl`, or directory of `.txt`/`.jsonl` files."""
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    docs: list[str] = []
    for f in files:
        if not f.is_file():
            continue
        if f.suffix == ".jsonl":
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, str):
                    docs.append(obj)
                elif isinstance(obj, dict):
                    txt = obj.get("text") or obj.get("content") or ""
                    if txt:
                        docs.append(str(txt))
        elif f.suffix in (".txt", ".md", ".py", ".rs", ".c", ".h"):
            text = f.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append(text)
    return docs


def pack_domain_sequences(
    tokenizer,
    texts: list[str],
    *,
    domain: str,
    target_seqs: int,
    seq_len: int,
    bos_id: int | None,
    eos_id: int,
    fingerprints: set[str],
    seen_hashes: set[str],
) -> list[dict]:
    """Tokenize and pack disjoint documents into fixed-length `seq_len` token sequences."""
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    buf: list[int] = []
    seqs: list[dict] = []
    for raw in texts:
        if len(seqs) >= target_seqs:
            break
        if not raw or not is_disjoint(raw, fingerprints):
            continue
        enc = tokenizer.encode(raw, add_special_tokens=False)
        ids = enc.ids
        if not ids:
            continue
        if any(t < 0 or t >= vocab_size for t in ids):
            raise ValueError("Tokenizer produced out-of-range token ID")
        if bos_id is not None and not buf:
            buf.append(bos_id)
        buf.extend(ids)
        buf.append(eos_id)
        while len(buf) >= seq_len and len(seqs) < target_seqs:
            chunk = buf[:seq_len]
            buf = buf[seq_len:]
            sig = hashlib.sha256(bytes(str(chunk), "ascii")).hexdigest()
            if sig in seen_hashes:
                continue
            seen_hashes.add(sig)
            seqs.append(dict(domain=domain, tokens=chunk))
    return seqs


def build_corpus(
    *,
    tokenizer_path: Path,
    output_path: Path,
    num_seqs: int = 256,
    seq_len: int = 1024,
    seed: int = 20261214,
    local_sources: dict[str, Path] | None = None,
    fetch_public: bool = False,
) -> dict:
    from tokenizers import Tokenizer

    tok_file = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    tokenizer = Tokenizer.from_file(str(tok_file))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    bos_id = tokenizer.token_to_id("<｜begin▁of▁sentence｜>")
    eos_id = tokenizer.token_to_id("<｜end▁of▁sentence｜>")
    if eos_id is None:
        eos_id = 1

    fingerprints = collect_eval_fingerprints()
    seen_hashes: set[str] = set()
    rng = random.Random(seed)
    all_seqs: list[dict] = []

    if local_sources:
        items = list(local_sources.items())
        base_quota = num_seqs // len(items)
        rem = num_seqs % len(items)
        for idx, (domain, path) in enumerate(items):
            quota = base_quota + (1 if idx < rem else 0)
            docs = load_local_texts(path)
            rng.shuffle(docs)
            packed = pack_domain_sequences(
                tokenizer,
                docs,
                domain=domain,
                target_seqs=quota,
                seq_len=seq_len,
                bos_id=bos_id,
                eos_id=eos_id,
                fingerprints=fingerprints,
                seen_hashes=seen_hashes,
            )
            if len(packed) < quota:
                raise ValueError(
                    f"Local source {domain!r} ({path}) yielded only {len(packed)}/{quota} "
                    f"sequences of length {seq_len}"
                )
            all_seqs.extend(packed)
    elif fetch_public:
        # Scale public quotas proportionally to requested num_seqs.
        base_total = sum(item[5] for item in PUBLIC_SOURCES)
        quotas = [max(1, round(item[5] * num_seqs / base_total)) for item in PUBLIC_SOURCES]
        while sum(quotas) > num_seqs:
            i = max(range(len(quotas)), key=lambda k: quotas[k])
            quotas[i] -= 1
        while sum(quotas) < num_seqs:
            i = min(range(len(quotas)), key=lambda k: quotas[k])
            quotas[i] += 1

        for (domain, dataset, config, split, kind, _), quota in zip(
            PUBLIC_SOURCES, quotas, strict=True
        ):
            docs: list[str] = []
            offset = (seed % 500) + (hash(domain) & 0xFF)
            packed: list[dict] = []
            attempts = 0
            while len(packed) < quota and attempts < 20:
                rows = fetch_hf_rows(dataset, config, split, offset=offset, length=100)
                if not rows:
                    break
                offset += len(rows)
                attempts += 1
                batch_docs = [_extract_row_text(r, kind, rng) for r in rows]
                batch_docs = [d for d in batch_docs if d]
                docs.extend(batch_docs)
                need = quota - len(packed)
                new_seqs = pack_domain_sequences(
                    tokenizer,
                    batch_docs,
                    domain=domain,
                    target_seqs=need,
                    seq_len=seq_len,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    fingerprints=fingerprints,
                    seen_hashes=seen_hashes,
                )
                packed.extend(new_seqs)
            if len(packed) < quota:
                raise RuntimeError(
                    f"Public dataset {dataset} ({domain}) yielded only {len(packed)}/{quota} sequences"
                )
            print(
                f"Packed {domain:12s}: {len(packed):3d} x {seq_len} tokens from {dataset}",
                flush=True,
            )
            all_seqs.extend(packed)
    else:
        raise ValueError("Provide either --source domain=path or --fetch-public")

    rng.shuffle(all_seqs)
    sequences = [
        dict(id=i, domain=entry["domain"], tokens=entry["tokens"])
        for i, entry in enumerate(all_seqs[:num_seqs])
    ]
    if len(sequences) != num_seqs or any(len(s["tokens"]) != seq_len for s in sequences):
        raise RuntimeError("Packed calibration corpus geometry mismatch")

    domain_counts = dict(sorted(Counter(s["domain"] for s in sequences).items()))
    payload = dict(
        schema_version=1,
        seed=seed,
        tokenizer_sha256=file_hash(tok_file),
        vocab_size=vocab_size,
        num_seqs=num_seqs,
        seq_len=seq_len,
        total_tokens=num_seqs * seq_len,
        eval_disjoint_windows=len(fingerprints),
        domain_counts=domain_counts,
        sequences=sequences,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output_path, payload, compact=True)
    summary = {k: v for k, v in payload.items() if k != "sequences"}
    summary["output"] = str(output_path)
    summary["bytes"] = output_path.stat().st_size
    summary["sha256"] = file_hash(output_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to tokenizer.json or model directory containing tokenizer.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Local text/JSONL source in the form domain=/path/to/file_or_dir (repeatable)",
    )
    parser.add_argument(
        "--fetch-public",
        action="store_true",
        help="Stream balanced multi-domain public datasets from Hugging Face Datasets Server",
    )
    args = parser.parse_args()

    local_sources = {}
    for spec in args.source:
        if "=" not in spec:
            parser.error(f"Expected --source domain=/path, got: {spec}")
        domain, path_str = spec.split("=", 1)
        local_sources[domain.strip()] = Path(path_str).resolve(strict=True)

    summary = build_corpus(
        tokenizer_path=args.tokenizer.resolve(strict=True),
        output_path=args.output.resolve(),
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        seed=args.seed,
        local_sources=local_sources or None,
        fetch_public=args.fetch_public,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
