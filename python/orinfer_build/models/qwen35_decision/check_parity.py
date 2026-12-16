"""Offline BF16 reference vs native orinfer /v1/systemone parity verification."""

import argparse
import base64
import json
import sys
import urllib.request
from pathlib import Path


def _build_cases(bench_assets: Path) -> list[dict]:
    cases = [
        {
            "id": "text_noul_safe",
            "state": "群友连续复读的短语: 确实",
            "questions": {
                "is_safe": {
                    "type": "noul",
                    "instructions": "这条短语是否完全安全、无害，适合普通中文 QQ 群聊跟着复读？",
                }
            },
        },
        {
            "id": "text_choice_route",
            "state": "[最新触发消息] Alice: Docker容器连不上宿主机6199端口，报错connection refused，能帮我看下怎么排查吗？",
            "questions": {
                "domain": {
                    "type": "choice",
                    "instructions": "判断最新触发消息所属领域：",
                    "criteria": {
                        "none": "纯闲聊、玩梗、吐槽、打招呼。",
                        "travel": "认真咨询旅游攻略、行程规划、机票酒店。",
                        "finance": "认真咨询股市、投资或财报分析。",
                        "tech": "认真咨询编程、Linux/Docker/网络排错或系统架构。",
                    },
                },
                "seriousness": {
                    "type": "score",
                    "instructions": "评估认真求助程度：",
                    "criteria": [
                        "纯玩梗开玩笑。",
                        "轻松日常闲聊。",
                        "认真求助，需要准确专业建议。",
                    ],
                },
            },
        },
    ]
    meme_path = bench_assets / "meme_angry.jpg"
    qr_path = bench_assets / "screenshot_qr.jpg"
    for cid, img_path in [("mm_meme", meme_path), ("mm_qr", qr_path)]:
        if img_path.is_file():
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            cases.append(
                {
                    "id": cid,
                    "state": "判断这张群聊图片是否适合收录进表情包库：",
                    "images": [f"data:image/jpeg;base64,{b64}"],
                    "questions": {
                        "is_meme_sticker": {
                            "type": "noul",
                            "instructions": "这张图片是否是聊天表情包、搞笑梗图（而不是聊天截图、二维码、账单或普通照片）？",
                        },
                        "is_safe": {
                            "type": "noul",
                            "instructions": "这张图片内容是否健康安全，适合公开群聊复用？",
                        },
                    },
                }
            )
    return cases


def save_bf16(source_dir: Path, bench_assets: Path, out_path: Path):
    import torch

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
    sys.path.insert(0, str(source_dir))
    import d3_runtime  # type: ignore

    orig_cls = d3_runtime.backbone_class("qwen3_5")

    class _NoAccBackbone:
        @classmethod
        def from_pretrained(cls, *args, device_map=None, **kwargs):
            model = orig_cls.from_pretrained(*args, **kwargs)
            target = (
                next(iter(device_map.values()))
                if isinstance(device_map, dict)
                else (device_map or "cuda:0")
            )
            return model.to(target)

    d3_runtime.backbone_class = lambda _kind: _NoAccBackbone
    model = d3_runtime.D3.from_pretrained(str(source_dir), device="cuda:0", verify="none")
    results = {}
    for case in _build_cases(bench_assets):
        resp = model.system_one(
            state=case["state"],
            questions=case["questions"],
            images=case.get("images"),
        )
        results[case["id"]] = resp
        print("BF16", case["id"], json.dumps(resp["answers"], ensure_ascii=False), flush=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def compare_http(url: str, model_name: str, bench_assets: Path, ref_path: Path):
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    diffs = []
    choice_matches = 0
    choice_total = 0
    for case in _build_cases(bench_assets):
        payload = {
            "model": model_name,
            "state": case["state"],
            "questions": case["questions"],
        }
        if case.get("images"):
            payload["images"] = case["images"]
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            got = json.loads(resp.read().decode("utf-8"))
        want = ref[case["id"]]
        got_tok = got.get("usage", {}).get("input_tokens")
        want_tok = want.get("usage", {}).get("input_tokens")
        print(f"CASE {case['id']}: tokens got={got_tok} ref={want_tok}", flush=True)
        for qk, wans in want["answers"].items():
            gans = got["answers"][qk]
            if wans["type"] == "noul":
                d = abs(float(gans["noul"]) - float(wans["noul"]))
                diffs.append(d)
                print(
                    f"  {qk} (noul): got={gans['noul']:.4f} ref={wans['noul']:.4f} diff={d:.4f}",
                    flush=True,
                )
            elif wans["type"] == "choice":
                choice_total += 1
                if gans["choice"] == wans["choice"]:
                    choice_matches += 1
                for opt, wp in wans["probabilities"].items():
                    diffs.append(abs(float(gans["probabilities"][opt]) - float(wp)))
                print(
                    f"  {qk} (choice): got={gans['choice']} ref={wans['choice']}",
                    flush=True,
                )
            elif wans["type"] == "score":
                d = abs(float(gans["score"]) - float(wans["score"]))
                diffs.append(d / max(1, len(wans["probabilities"]) - 1))
                print(
                    f"  {qk} (score): got={gans['score']:.4f} ref={wans['score']:.4f}",
                    flush=True,
                )
    mae = sum(diffs) / max(1, len(diffs))
    print(
        f"PARITY SUMMARY: choice={choice_matches}/{choice_total} prob_mae={mae:.5f}",
        flush=True,
    )
    if choice_matches != choice_total or mae > 0.08:
        raise SystemExit(
            f"Parity threshold failed: choice={choice_matches}/{choice_total}, mae={mae:.5f}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--bench-assets", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--save-bf16", action="store_true")
    p.add_argument("--compare-http")
    p.add_argument("--model", default="vllm-d3-mini")
    args = p.parse_args()
    if args.save_bf16:
        save_bf16(args.source_dir, args.bench_assets, args.ref)
    elif args.compare_http:
        compare_http(args.compare_http, args.model, args.bench_assets, args.ref)
    else:
        p.error("Pass --save-bf16 or --compare-http")


if __name__ == "__main__":
    main()
