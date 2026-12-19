"""Compare native WeMM-Embedding-2B S3 embeddings against official BF16 on Orin.

Validates short/long text, visual documents, multi-image, interleaved inputs,
Matryoshka truncation (64/256/1024/2048), CUDA Graph full vs off, and batch
order invariance against the original BF16 checkpoint.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from orinfer_build.common.files import write_json


def native(args, name, request, graph):
    path = args.output / f"{name}.request.json"
    write_json(path, request)
    started = time.perf_counter()
    result = subprocess.run(
        [str(args.engine), "embed-model", str(args.model), str(path), "--cuda-graph", graph],
        capture_output=True,
        text=True,
        check=False,
    )
    (args.output / f"{name}-{graph}.stderr").write_text(result.stderr)
    result.check_returncode()
    report = json.loads(result.stdout)
    report["process_to_complete_s"] = time.perf_counter() - started
    write_json(args.output / f"{name}-{graph}.json", report)
    vectors = np.array([d["embedding"] for d in report["response"]["data"]], np.float32)
    return vectors, report


def _make_doc_image(
    path: Path, title: str, lines: list[str], size=(640, 480), accent=(30, 80, 160)
):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size[0], 52], fill=accent)
    draw.text((16, 16), title, fill="white")
    y = 72
    for line in lines:
        draw.text((20, y), line, fill=(20, 20, 20))
        y += 28
    img.save(path)
    return path


def run(args):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    from orinfer_build.compiler.cuda.common import configure

    configure()
    args.output.mkdir(parents=True, exist_ok=True)

    long_doc = (
        "Jetson AGX Orin 64GB executes quantized multimodal embedding models with two-stage "
        "E8P lattice quantization, signed block-128 Hadamard rotation, and Gated DeltaNet "
        "linear attention with FP32 recurrent state. "
    ) * 32

    docs = [
        "Jetson AGX Orin 64GB features an Ampere SM87 GPU with 2048 CUDA cores and 64 GB LPDDR5 unified memory.",
        "Jetson Orin Nano 8GB features an Ampere SM87 GPU with 1024 CUDA cores and 8 GB LPDDR5 memory.",
        "苹果树在春季开花，秋季结果。果园需要定期灌溉和施肥。",
        "Rust 通过所有权系统和借用检查器在编译期防止悬空指针和数据竞争。",
        "In Q3 2026, Cloud Infrastructure revenue reached $14.8B (+28.4% YoY) with 68.5% gross margin.",
        "Sichuan mapo tofu simmers silken tofu with minced beef, Pixian doubanjiang, and Sichuan peppercorn.",
        long_doc,
    ]
    queries = [
        "What are the memory size and CUDA core count of Jetson AGX Orin 64GB?",
        "How much memory does Jetson Orin Nano 8GB have?",
        "Rust 如何保证内存安全？",
        "What was Cloud Infrastructure revenue growth in Q3 2026?",
    ]

    img_orin = _make_doc_image(
        args.output / "doc_orin.png",
        "Jetson AGX Orin 64GB Spec",
        [
            "GPU: Ampere SM87, 2048 CUDA cores",
            "Memory: 64 GB LPDDR5, 204.8 GB/s",
            "Power: 15W / 30W / 50W / MAXN",
        ],
        size=(640, 448),
    )
    img_finance = _make_doc_image(
        args.output / "doc_finance.png",
        "Q3 2026 Financial Highlights",
        [
            "Cloud Infrastructure: $14.8B (+28.4% YoY)",
            "Gross Margin: 68.5%",
            "Operating Income: $6.1B",
        ],
        size=(640, 448),
        accent=(140, 40, 40),
    )
    img_nonaligned = args.output / "doc_orin_nonaligned.png"
    with Image.open(img_orin) as im:
        im.resize((503, 357), Image.Resampling.BICUBIC).save(img_nonaligned)

    multimodal = [
        dict(images=[str(img_orin)]),
        dict(images=[str(img_finance)]),
        dict(images=[str(img_nonaligned)]),
        dict(text="Specification summary of Jetson AGX Orin 64GB.", images=[str(img_orin)]),
        dict(
            text="Two pages: hardware spec and Q3 report.", images=[str(img_orin), str(img_finance)]
        ),
    ]
    documents = docs + multimodal + [docs[0], multimodal[0]]
    requests = dict(
        documents=dict(input=documents, input_type="document"),
        queries=dict(input=queries, input_type="query"),
    )

    native_vectors, reports = {}, {}
    for name, request in requests.items():
        native_vectors[name], reports[name] = native(args, name, request, "full")

    direct, direct_report = native(args, "documents", requests["documents"], "off")
    graph_error = float(np.max(np.abs(direct - native_vectors["documents"])))
    assert graph_error < 1e-5, f"CUDA Graph vs direct mismatch: {graph_error}"
    assert np.max(np.abs(direct[0] - direct[-2])) < 1e-6, "Duplicate text drift"
    assert np.max(np.abs(direct[len(docs)] - direct[-1])) < 1e-6, "Duplicate image drift"

    reverse, _ = native(args, "reverse", dict(input=documents[::-1], input_type="document"), "full")
    order_error = float(np.max(np.abs(reverse[::-1] - direct)))
    assert order_error < 1e-5, f"Batch order invariance mismatch: {order_error}"

    # Verify Matryoshka dimensions=256 native truncation + renormalization
    mrl256_native, _ = native(
        args, "queries_mrl256", dict(input=queries, input_type="query", dimensions=256), "full"
    )
    q256_manual = native_vectors["queries"][:, :256]
    q256_manual = q256_manual / np.linalg.norm(q256_manual, axis=-1, keepdims=True)
    mrl256_err = float(np.max(np.abs(mrl256_native - q256_manual)))
    assert mrl256_err < 1e-5, f"Matryoshka 256 truncation mismatch: {mrl256_err}"

    # Official BF16 reference comparison
    orig_solve = torch.linalg.solve_triangular

    def _cpu_solve_triangular(a, b, *, upper=False, unitriangular=False, left=True, out=None):
        res = orig_solve(a.cpu(), b.cpu(), upper=upper, unitriangular=unitriangular, left=left).to(
            a.device
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    torch.linalg.solve_triangular = _cpu_solve_triangular
    processor = AutoProcessor.from_pretrained(args.original, local_files_only=True)
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.original,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )

    def reference(item):
        text = item if isinstance(item, str) else item.get("text")
        source_images = [] if isinstance(item, str) else item.get("images", [])
        content = [dict(type="image", image=Image.open(p).convert("RGB")) for p in source_images]
        if text:
            content.append(dict(type="text", text=text))
        messages = [dict(role="user", content=content)]
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        pil_images = [Image.open(p).convert("RGB") for p in source_images] or None
        inputs = processor(text=rendered, images=pil_images, return_tensors="pt")
        inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.inference_mode():
            model.model.rope_deltas = None
            out = model.model(**inputs).last_hidden_state
            vec = F.normalize(out[:, -1, :].float(), dim=-1)[0].cpu().numpy()
        return vec, inputs["input_ids"][0].tolist()

    references, records = {}, []
    for name, request in requests.items():
        pairs = [reference(item) for item in request["input"]]
        references[name] = np.stack([v for v, _ in pairs])
        actual = native_vectors[name]
        mrl_stats = {}
        for dim in (64, 256, 1024, 2048):
            a = actual[:, :dim]
            a = a / np.linalg.norm(a, axis=-1, keepdims=True)
            b = references[name][:, :dim]
            b = b / np.linalg.norm(b, axis=-1, keepdims=True)
            cos = (a * b).sum(-1)
            sa, sb = a @ a.T, b @ b.T
            mask = ~np.eye(len(a), dtype=bool)
            mrl_stats[str(dim)] = dict(
                mean=float(cos.mean()),
                min=float(cos.min()),
                sim_mae=float(np.abs(sa[mask] - sb[mask]).mean()),
            )
        cos2048 = (actual * references[name]).sum(-1)
        records.append(
            dict(
                kind=name,
                cosine=cos2048.tolist(),
                min_cosine=float(cos2048.min()),
                mean_cosine=float(cos2048.mean()),
                mrl=mrl_stats,
                input_tokens=[len(ids) for _, ids in pairs],
            )
        )
        assert float(cos2048.min()) > 0.96, records[-1]
        assert float(cos2048.mean()) > 0.98, records[-1]
        assert (
            sum(len(ids) for _, ids in pairs) == reports[name]["response"]["usage"]["prompt_tokens"]
        ), (sum(len(ids) for _, ids in pairs), reports[name]["response"]["usage"]["prompt_tokens"])

    q, d = native_vectors["queries"], native_vectors["documents"]
    refq, refd = references["queries"], references["documents"]
    top_text = (q @ d[: len(docs)].T).argmax(-1)
    ref_top_text = (refq @ refd[: len(docs)].T).argmax(-1)
    assert np.array_equal(top_text, ref_top_text), (top_text, ref_top_text)

    # Cross-modal text->VisDoc retrieval (doc_orin vs doc_finance)
    vis_scores = q @ d[len(docs) : len(docs) + 2].T
    ref_vis_scores = refq @ refd[len(docs) : len(docs) + 2].T
    assert vis_scores[0].argmax() == 0 and ref_vis_scores[0].argmax() == 0
    assert vis_scores[3].argmax() == 1 and ref_vis_scores[3].argmax() == 1

    return dict(
        passed=True,
        reference="Official tencent/WeMM-Embedding-2B BF16",
        comparisons=records,
        graph_max_abs=graph_error,
        order_max_abs=order_error,
        mrl256_max_abs=mrl256_err,
        text_top1=top_text.tolist(),
        bf16_text_top1=ref_top_text.tolist(),
        native_load=reports["documents"]["load"],
        document_inference_s=reports["documents"]["inference_s"],
        query_inference_s=reports["queries"]["inference_s"],
        direct_inference_s=direct_report["inference_s"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["output", "model", "original", "engine"]:
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    rep = run(args)
    write_json(args.output / "report.json", rep)
    print(
        "PASS WeMM-Embedding-2B S3 native text/long/visdoc/multi-image/MRL/graph vs BF16",
        flush=True,
    )


if __name__ == "__main__":
    main()
