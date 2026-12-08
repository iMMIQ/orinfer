"""Select shared A2 projection configurations across real token-row lengths.

Reads the native build contract and real checkpoint weights. Candidate kernels
share the projection factory, bounded row ABI and capacity-backed operands.
Only the selected library replaces each geometry in the published model plan.
"""

from orinfer_build.common.paths import ROOT


import argparse
from dataclasses import MISSING, dataclass, fields
import ctypes
from copy import deepcopy
from functools import partial
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from orinfer_build.common.files import atomic_json, file_hash
from orinfer_build.models.deepseek_v41.assembly import unit_scale_manifests
from orinfer_build.contracts.row_selection import bounded_choices, guarded_winner, samples
from orinfer_build.tuning.ascend import (
    kernel_entry,
    measurement_identity,
    npu_benchmark,
    verified_manifest,
)
from orinfer_build.tuning.tuning import (
    compile_candidates,
    measure,
    read_record,
    record_path,
    retain_valid_timings,
    write_record,
)


def projection_configs(
    parameters, pipeline_only=False, wide_integer=False, joint=False, row_tile_only=False
):
    baseline = {
        key: parameters.get(key, default)
        for key, default in (
            ("tile_m", 16),
            ("tile_n", 64),
            ("block_k", 128),
            ("pipeline_stages", 0),
        )
    }
    if row_tile_only:
        configs = [
            dict(baseline, tile_m=m) for m in sorted({baseline["tile_m"], 16, 32, 64, 128, 256})
        ]
    elif joint:
        configs = [
            dict(baseline, tile_m=m, tile_n=n, block_k=k, pipeline_stages=s)
            for m, n, k, s in (
                (32, 128, 128, 2),
                (32, 128, 512, 2),
                (32, 64, 512, 2),
                (64, 64, 512, 2),
                (64, 64, 128, 2),
                (64, 128, 128, 0),
                (64, 128, 128, 2),
                (64, 128, 128, 3),
                (128, 64, 128, 2),
                (128, 128, 128, 2),
                (128, 128, 256, 2),
                (128, 128, 512, 3),
                (256, 128, 512, 2),
                (64, 128, 256, 2),
                (64, 128, 512, 2),
            )
            if parameters["reduction"] % k == 0 and (s == 0 or parameters["reduction"] // k >= s)
        ]
        if parameters["integer"] and parameters["output"] % 192 == 0:
            configs += [
                dict(baseline, tile_m=m, tile_n=n, block_k=512, pipeline_stages=s)
                for m, n, s in (
                    (256, 96, 0),
                    (256, 96, 2),
                    (128, 192, 0),
                    (128, 192, 2),
                    (64, 192, 2),
                )
                if parameters["reduction"] % 512 == 0
            ]
        if parameters["integer"]:
            # Aligned divisors cover short/irregular K without a geometry-specific
            # kernel. Keep the established long-K search and add a bounded set
            # for K tiles absent from it.
            represented = {c["block_k"] for c in configs}
            configs += [
                dict(baseline, tile_m=m, tile_n=128, block_k=k, pipeline_stages=s)
                for k in range(32, min(parameters["reduction"], 512) + 1, 32)
                if k not in represented and parameters["reduction"] % k == 0
                for m, s in ((64, 0), (128, 0), (64, 2))
                if s == 0 or parameters["reduction"] // k >= s
            ]
    elif wide_integer:
        configs = [
            dict(baseline, tile_m=128, tile_n=256, pipeline_stages=s)
            for s in (0, 2, 3)
            if s == 0 or parameters["reduction"] // baseline["block_k"] >= s
        ]
    elif pipeline_only:
        configs = [
            dict(baseline, pipeline_stages=s, tile_m=m)
            for s in (0, 2, 3)
            for m in sorted({baseline["tile_m"], 128} | ({256} if parameters["integer"] else set()))
            if s == 0 or parameters["reduction"] // baseline["block_k"] >= s
        ]
    else:
        configs = [
            dict(baseline, tile_m=m, tile_n=n, block_k=k)
            for m in (16, 32, 64)
            for n in (64, 128)
            for k in sorted({128, 256, 512, baseline["block_k"]})
            if parameters["reduction"] % k == 0
        ]
    unique = [baseline]
    for config in configs:
        width = math.gcd(parameters["output"], config["tile_n"])
        item_bytes = 1 if parameters["integer"] else 2
        m, k, stages = config["tile_m"], config["block_k"], config["pipeline_stages"]
        if (
            config not in unique
            and m * width * 4 <= 131072
            and width * 128 * item_bytes <= 32768
            and max(1, stages) * k * (m + width) * item_bytes <= 524032
        ):
            unique.append(config)
    return unique


def preserve_small_rows(existing, measured, variants, old, chosen, capacity):
    """Keep the published small-row computation when tuning only larger packets."""
    limit = min(capacity, 128)
    if set(range(1, limit + 1)) <= set(measured):
        return variants
    if variants:
        raise ValueError("Incomplete small-row tuning cannot replace published choices")
    result = []
    for rows in range(1, limit + 1):
        selected = next(
            (
                item["kernels"]
                for item in existing
                if item["min_rows"] <= rows <= item["max_rows"]
                and rows % item.get("multiple_of", 1) == 0
            ),
            [old],
        )
        if selected == [chosen]:
            continue
        if result and result[-1]["max_rows"] + 1 == rows and result[-1]["kernels"] == selected:
            result[-1]["max_rows"] = rows
        else:
            result.append(dict(min_rows=rows, max_rows=rows, multiple_of=1, kernels=list(selected)))
    return result


@dataclass(frozen=True)
class Options:
    plan: Path
    model_dir: Path
    output: Path
    package_output: Path | None = None
    rows: list[int] | None = None
    maximum_regression: float = 0.05
    weight_buffers: int = 1
    device: int = 7
    compile_workers: int = 4
    geometry: list[list[int]] | None = None
    local_only: bool = False
    decode_only: bool = False
    min_capacity: int = 1
    grid_only: bool = False
    pipeline_only: bool = False
    bf16_output: bool = False
    joint: bool = False
    wide_integer: bool = False
    row_tile_only: bool = False


def tune(args: Options):
    if (
        sum(
            (
                args.grid_only,
                args.pipeline_only,
                args.bf16_output,
                args.joint,
                args.wide_integer,
                args.row_tile_only,
            )
        )
        > 1
    ):
        raise ValueError("Choose one projection search mode")
    max_workers = max(8, os.cpu_count() or 8)
    if not 1 <= args.compile_workers <= max_workers:
        raise ValueError(f"compile workers must be in 1..{max_workers}")
    if not 1 <= args.min_capacity <= 4096:
        raise ValueError("minimum capacity must be in 1..4096")
    if not 1 <= args.weight_buffers <= 64:
        raise ValueError("weight buffers must be in 1..64")
    if not math.isfinite(args.maximum_regression) or not 0 <= args.maximum_regression <= 1:
        raise ValueError("maximum regression must be finite, within 0..1")
    args.output.mkdir(parents=True, exist_ok=True)
    import torch
    import torch_npu  # noqa: F401
    from kernels.shared.rows import row_count
    from orinfer_build.compiler.ascend.build import LOWER_LOCK, compile_kernel
    from kernels.ascend.dense import projection
    from orinfer_build.contracts.ascend.geometry import physical_shapes

    torch.set_num_threads(4)
    torch.manual_seed(20261002)
    torch.npu.set_device(args.device)
    base = args.plan.parent
    model = json.loads(args.plan.read_text())
    selections = model.setdefault("row_selections", {})
    index = json.loads((args.model_dir / model["index"]["file"]).read_text())["weight_map"]
    definitions = {b["name"]: b for b in model["ranks"][0]["buffers"]}
    unit_scales = unit_scale_manifests(model, base) if args.bf16_output else set()
    groups = {}
    for packet in model["ranks"][0]["packets"]:
        if args.decode_only and not packet.get("batch_decode", False):
            continue
        if args.rows and packet.get("max_rows", packet["rows"]) < min(args.rows):
            continue
        for step in packet["body"] + packet["head"]:
            if step["op"] != "kernel" or step["manifest"] in groups:
                continue
            manifest = json.loads((base / step["manifest"]).read_text())
            if manifest["op"] == "dense.projection" and "_row_capacity" in manifest["parameters"]:
                if manifest["parameters"]["_row_capacity"] < args.min_capacity:
                    continue
                if args.bf16_output and step["manifest"] not in unit_scales:
                    continue
                if (
                    args.geometry
                    and [manifest["parameters"]["output"], manifest["parameters"]["reduction"]]
                    not in args.geometry
                ):
                    continue
                if (
                    args.local_only
                    and step.get("fixed_rows") != manifest["parameters"]["_row_capacity"]
                    and "row_expression" not in step
                ):
                    continue
                groups[step["manifest"]] = (
                    manifest,
                    definitions[step["buffers"][1]],
                    definitions[step["buffers"][3]],
                )
    if not groups:
        raise ValueError("No dynamic projection kernels match the selected geometry and scope")
    replacements = {}
    for old, (manifest, weight, scaling) in groups.items():
        parameters = dict(manifest["parameters"])
        capacity = parameters.pop("_row_capacity")
        grid_limit = parameters.pop("_grid_limit", 64)
        if args.wide_integer and (not parameters["integer"] or parameters["output"] % 256):
            continue
        measured = (
            sorted({r for r in args.rows if 1 <= r <= capacity})
            if args.rows
            else sorted(set(samples(capacity)) | set(range(1, min(capacity, 128) + 1)))
        )
        if not measured:
            raise ValueError("Missing bounded prefill measurements")
        bank = read_bank(
            base,
            args.model_dir,
            index,
            weight,
            manifest["operands"][1]["dtype"],
            manifest["operands"][1]["shape"],
        )
        channel = (
            read_bank(base, args.model_dir, index, scaling, "f32", [parameters["output"]])
            .float()
            .reshape(-1)
            if parameters["integer"]
            else None
        )
        configs = projection_configs(
            parameters, args.pipeline_only, args.wide_integer, args.joint, args.row_tile_only
        )
        if args.bf16_output:
            current = parameters.get("unit_scale", False)
            configs = [dict(configs[0], unit_scale=unit) for unit in (current, not current)]
        if args.grid_only:
            configs = [
                dict(configs[0], grid_limit=g) for g in dict.fromkeys((grid_limit, 64, 128, 256))
            ]
        baseline = configs[0]

        def compile_one(config):
            compiled_parameters = dict(parameters, **config)
            selected_grid = compiled_parameters.pop("grid_limit", grid_limit)
            params = dict(compiled_parameters)
            params["rows"] = row_count(capacity, True)
            with LOWER_LOCK:
                function = projection(**params)
                shapes = physical_shapes(function, capacity)
            operands = deepcopy(manifest["operands"])
            for operand, shape in zip(operands, shapes, strict=True):
                if operand["access"] == "scratch":
                    if math.prod(shape) > math.prod(operand["shape"]):
                        raise ValueError("Candidate exceeds the shared scratch allocation")
                    operand["shape"] = shape
            return compile_kernel(
                function,
                manifest["op"],
                operands,
                compiled_parameters,
                base / "cache",
                row_capacity=capacity,
                grid_limit=selected_grid,
            )

        current = json.loads(compile_one(baseline).read_text())
        identity = dict(
            source=current["source_sha256"],
            compiler=current["compiler"],
            device=torch.npu.get_device_name(args.device),
            parameters=parameters,
            configs=configs,
            samples=measured,
            maximum_regression=args.maximum_regression,
            calls_per_replay=max(16, args.weight_buffers),
            weight_buffers=args.weight_buffers,
            seed=20261002,
            weight=weight,
            weight_sha256=file_hash_bytes(bank),
            scale_sha256=file_hash_bytes(channel) if channel is not None else None,
            scale=scaling,
            existing_small_rows=selections.get(old, []),
            published_manifest=old,
            published_descriptor_sha256=file_hash(base / old),
            tuner_sha256=file_hash(Path(__file__)),
            measurement=measurement_identity(),
            assembly_sha256=file_hash(Path(__file__).with_name("assembly.py")),
            geometry_sha256=file_hash(ROOT / "python/orinfer_build/contracts/ascend/geometry.py"),
        )
        record = record_path(args.output, identity)

        def valid_record(record):
            names = {record["manifest"]} | {p for v in record["variants"] for p in v["kernels"]}
            unchanged = record.get("unchanged")
            if unchanged and (
                record["manifest"] != old or record["variants"] != identity["existing_small_rows"]
            ):
                return False
            return all(
                verified_manifest(base, name, compiled_like=None if unchanged else current)
                is not None
                for name in names
            )

        cached = read_record(record, identity, valid_record)
        if cached is not None:
            replacements[old] = cached["manifest"]
            selections.pop(old, None)
            if cached["variants"]:
                selections[cached["manifest"]] = cached["variants"]
            continue

        with ThreadPoolExecutor(max_workers=args.compile_workers) as pool:
            futures = {json.dumps(c, sort_keys=True): pool.submit(compile_one, c) for c in configs}
            paths, legal, rejected = compile_candidates(
                configs,
                lambda c: futures[json.dumps(c, sort_keys=True)].result(),
                tolerate_failures=True,
            )
        if not legal or legal[0] != baseline:
            raise ValueError("The validated baseline did not compile")
        entries = [kernel_entry(path) for path in paths]
        n, k = parameters["output"], parameters["reduction"]
        integer = parameters["integer"]
        activation = (
            torch.randint(
                -127, 128, (capacity, parameters.get("activation_stride") or k), dtype=torch.int8
            )
            if integer
            else torch.randn(capacity, parameters.get("activation_stride") or k).bfloat16()
        ).npu()
        device_weight = bank.npu()
        device_weights = [device_weight] + [
            device_weight.clone() for _ in range(args.weight_buffers - 1)
        ]
        weight_cursor = 0
        token_scale = (torch.rand(capacity) * 0.01 if integer else torch.ones(capacity)).npu()
        channel_scale = (channel if integer else torch.ones(n)).npu()
        out = torch.empty((capacity + 64, n), dtype=torch.bfloat16, device="npu")
        scratch_rows = manifest["operands"][5]["shape"][0]
        scratch = torch.empty(
            (scratch_rows + 64, n),
            dtype=torch.int32 if integer else torch.float32,
            device="npu",
        )
        tensors = [activation, device_weight, token_scale, channel_scale, out, scratch]
        pointers = (ctypes.c_void_p * len(tensors))(*[t.data_ptr() for t in tensors])
        measurements = []
        invalid = set()
        for rows in measured:

            def launch(index):
                nonlocal weight_cursor
                pointers[1] = device_weights[weight_cursor].data_ptr()
                weight_cursor = (weight_cursor + 1) % len(device_weights)
                status = entries[index](
                    pointers, len(tensors), rows, torch.npu.current_stream()._as_parameter_
                )
                if status:
                    raise RuntimeError(f"A2 candidate launch failed: {status}")

            out.fill_(17)
            launch(0)
            torch.npu.synchronize()
            expected = out[:rows].clone()
            times = {}
            for i in range(len(entries)):
                if i in invalid:
                    continue
                out.fill_(17)
                scratch.fill_(17)

                def run():
                    launch(i)

                def check():
                    torch.npu.synchronize()
                    torch.testing.assert_close(
                        out[:rows],
                        expected,
                        atol=0 if integer else 0.003,
                        rtol=0 if integer else 0.008,
                    )
                    assert bool((out[rows:] == 17).all()), "A2 projection wrote the tail"
                    assert bool((scratch[scratch_rows:] == 17).all()), (
                        "A2 projection exceeded scratch"
                    )

                def change():
                    activation.neg_()
                    expected.neg_()

                try:
                    timing = measure(
                        run,
                        check_initial=True,
                        budget_ms=2,
                        max_repetitions=32,
                        change=change,
                        check=check,
                        benchmark=partial(
                            npu_benchmark, calls_per_replay=max(16, args.weight_buffers)
                        ),
                    )
                except AssertionError as error:
                    if i == 0:
                        raise
                    invalid.add(i)
                    rejected.append(
                        dict(config=legal[i], rows=rows, stage="numeric", reason=str(error))
                    )
                    print(
                        json.dumps(dict(rejected=legal[i], rows=rows, reason=str(error))),
                        flush=True,
                    )
                    continue
                times[str(i)] = timing
            measurements.append(dict(rows=rows, times=times))
        retain_valid_timings(measurements, invalid)
        selected = int(guarded_winner(measurements, maximum_regression=args.maximum_regression))
        chosen = str(paths[selected].relative_to(base))
        variants = [
            dict(
                min_rows=v["min_rows"],
                max_rows=v["max_rows"],
                multiple_of=1,
                kernels=[str(paths[int(v["implementation"])].relative_to(base))],
            )
            for v in bounded_choices(measurements, str(selected), min(capacity, 128))
        ]
        unchanged = selected == 0 and not variants
        if unchanged:
            # A tie/no-win must retain the deployed library and its existing
            # small-row choices, rather than republishing a new baseline build.
            chosen, variants = old, deepcopy(selections.get(old, []))
        else:
            variants = preserve_small_rows(
                selections.get(old, []), measured, variants, old, chosen, capacity
            )
        result = dict(
            identity=identity,
            measurements=measurements,
            rejected=rejected,
            config=legal[selected],
            manifest=chosen,
            variants=variants,
            unchanged=unchanged,
        )
        write_record(record, result)
        replacements[old] = chosen
        selections.pop(old, None)
        if variants:
            selections[chosen] = variants
        print(json.dumps(dict(geometry=[n, k, integer], **result)), flush=True)
        tensors = activation = device_weight = token_scale = channel_scale = out = scratch = (
            bank
        ) = None
        torch.npu.synchronize()
        device_weights = None
        torch.npu.empty_cache()
    for rank in model["ranks"]:
        for packet in rank["packets"]:
            for step in packet["body"] + packet["head"]:
                if step["op"] == "kernel":
                    for key in ("manifest", "uncompacted_manifest"):
                        if step.get(key) is not None:
                            step[key] = replacements.get(step[key], step[key])
    from orinfer_build.models.deepseek_v41.assembly import (
        compact_buffers,
        publish_package,
        validate_rows,
    )

    model = compact_buffers(model)
    validate_rows(model, base, model_dir=args.model_dir)
    atomic_json(args.plan.with_name(args.plan.stem + "-tuned.json"), model)
    if args.package_output:
        count = publish_package(model, base, args.package_output)
        print(json.dumps(dict(package=str(args.package_output), assets=count)), flush=True)
    return args.plan.with_name(args.plan.stem + "-tuned.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--package-output", type=Path, help="Publish only selected native assets")
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--maximum-regression", type=float)
    p.add_argument(
        "--weight-buffers",
        type=int,
        help="Rotate distinct copies of the real weight bank during Graph measurement",
    )
    p.add_argument("--device", type=int)
    p.add_argument("--compile-workers", type=int)
    p.add_argument(
        "--geometry",
        type=int,
        nargs=2,
        action="append",
        metavar=("N", "K"),
        help="Limit tuning to these measured output/reduction geometries",
    )
    p.add_argument(
        "--local-only",
        action="store_true",
        help="Tune only dynamic projection kernels with an explicit local row binding",
    )
    p.add_argument("--decode-only", action="store_true", help="Tune the shared batch decode family")
    p.add_argument(
        "--min-capacity",
        type=int,
        help="Limit tuning to physical row capacities at least this large",
    )
    search = p.add_mutually_exclusive_group()
    search.add_argument(
        "--grid-only", action="store_true", help="Measure same-source 64/128/256 CTA bounds"
    )
    search.add_argument("--pipeline-only", action="store_true")
    search.add_argument(
        "--bf16-output",
        action="store_true",
        help="Compare shared BF16 Vector and direct Fixpipe output after verifying unit scales",
    )
    search.add_argument("--joint", action="store_true", help="Joint M/N/K/pipeline candidates")
    search.add_argument(
        "--row-tile-only",
        action="store_true",
        help="Compare M64/M128/M256 while preserving the published N/K/pipeline schedule",
    )
    search.add_argument(
        "--wide-integer",
        action="store_true",
        help="Compare the current INT8 schedule with M128/N256 and legal pipeline stages",
    )
    p.set_defaults(**{f.name: f.default for f in fields(Options) if f.default is not MISSING})
    return tune(Options(**vars(p.parse_args())))


def read_weight(root, index, weight):
    import torch
    from safetensors import safe_open

    def read(name, rows=None, columns=None):
        with safe_open(root / index[name], framework="pt", device="cpu") as archive:
            return archive.get_slice(name)[rows or slice(None), columns or slice(None)].contiguous()

    if weight["kind"] == "matrix":
        return read(
            weight["name"],
            slice(weight["first_row"], weight["first_row"] + weight["rows"]),
            slice(weight["first_column"], weight["first_column"] + weight["columns"]),
        )
    if weight["kind"] != "shared":
        raise ValueError("Unsupported projection weight representation")
    prefix, rank, plane = weight["prefix"], weight["rank"], weight["plane"]
    if plane == "down":
        return read(prefix + ".w2.weight", columns=slice(rank * 288, (rank + 1) * 288))
    suffix = ".weight_scale" if plane == "scale" else ".weight"
    return torch.cat(
        [
            read(prefix + part + suffix, slice(rank * 288, (rank + 1) * 288))
            for part in (".w1", ".w3")
        ]
    )


def read_prepared_bank(root, index, definition, dtype, shape):
    """Read one released physical tensor, including flattened scale views."""
    from orinfer_build.weights.safetensors_source import SIZES, local_header, relative_name

    tensor = definition["prepared_tensor"]
    kind = {"i8": "I8", "bf16": "BF16", "f32": "F32"}[dtype]
    path = root / relative_name(index[tensor["name"]])
    begin, header = local_header(path)
    actual = header.get(tensor["name"])
    size = math.prod(shape) * SIZES[kind]
    if (
        actual is None
        or actual["dtype"] != kind
        or tensor["dtype"] != kind
        or actual["shape"] != tensor["shape"]
        or actual["data_offsets"][1] - actual["data_offsets"][0] != size
        or definition["bytes"] != size
    ):
        raise ValueError("Released projection tensor differs from its dtype, shape or byte span")
    data = bytearray(size)
    with path.open("rb") as stream:
        stream.seek(begin + actual["data_offsets"][0])
        if stream.readinto(data) != size:
            raise ValueError("Truncated released projection tensor")
    return data


def read_bank(base, root, index, definition, dtype, shape):
    """Read a logical NT bank from checkpoint, prepared files or released tensors."""
    import math
    import torch

    if "weight" in definition:
        value = read_weight(root, index, definition["weight"])
    elif "prepared_tensor" in definition:
        kind = {"i8": torch.int8, "bf16": torch.bfloat16, "f32": torch.float32}[dtype]
        value = torch.frombuffer(
            read_prepared_bank(root, index, definition, dtype, shape), dtype=kind
        )
    else:
        source = definition.get("prepared_weight") or definition.get("data", {}).get("file")
        if source is None:
            raise ValueError("Projection bank has no offline weight source")
        kind = {"i8": torch.int8, "bf16": torch.bfloat16, "f32": torch.float32}[dtype]
        path = base / source
        elements = math.prod(shape)
        if path.stat().st_size != elements * torch.empty((), dtype=kind).element_size():
            raise ValueError("Prepared projection bank differs from its logical tensor span")
        value = torch.from_file(str(path), shared=False, size=elements, dtype=kind)
    return value.reshape(shape).contiguous()


def file_hash_bytes(tensor):
    import hashlib

    return hashlib.sha256(
        tensor.view(-1).view(__import__("torch").uint8).numpy().tobytes()
    ).hexdigest()


def baseline_configs(parameters, configs):
    """Compare candidates with the published schedule, including previously tuned tiles."""
    baseline = {key: parameters.get(key, value) for key, value in configs[0].items()}
    return [baseline] + [config for config in configs if config != baseline]


def head_configs(parameters):
    """Keep the released head tile as reference and preserve its output layout."""
    baseline = dict(
        tile_m=parameters.get("tile_m", 16),
        tile_n=parameters.get("tile_n", 32),
        pipeline_stages=parameters.get("pipeline_stages", 0),
    )
    configs = [baseline]
    for m, s in ((baseline["tile_m"], 3), (128, 0), (128, 3)):
        candidate = dict(baseline, tile_m=m, pipeline_stages=s)
        if candidate not in configs:
            configs.append(candidate)
    return configs


def canonical_partials(values, rows, output, tile_n):
    """Compare logical columns/splits, excluding unpublished vocabulary padding."""
    blocks = (output + tile_n - 1) // tile_n
    return (
        values[:rows]
        .reshape(rows, blocks, 8, tile_n)
        .swapaxes(2, 3)
        .reshape(rows, blocks * tile_n, 8)[:, :output, :]
    )


def head_row_policy(records, contracts, maximum_regression=0.1):
    """Choose a fallback and one measured larger-row interval with matching ABI."""
    from orinfer_build.contracts.row_selection import guarded_winner

    def signature(spec):
        return json.dumps(
            {
                **{
                    k: spec.get(k)
                    for k in ("op", "source_sha256", "compiler", "target", "operands")
                },
                "parameters": {
                    k: v
                    for k, v in spec["parameters"].items()
                    if k not in ("tile_m", "pipeline_stages", "_grid_limit")
                },
            },
            sort_keys=True,
        )

    names = sorted(contracts)
    policies = [dict(default=name, variant=None, minimum=1) for name in names]
    for fallback in names:
        for variant in names:
            if fallback == variant or signature(contracts[fallback]) != signature(
                contracts[variant]
            ):
                continue
            policies += [
                dict(default=fallback, variant=variant, minimum=row)
                for row in sorted({r["rows"] for r in records})
                if row > 1
            ]
    cases = [
        dict(
            rows=r["rows"],
            times={
                str(i): r["times"][
                    p["variant"]
                    if p["variant"] is not None and r["rows"] >= p["minimum"]
                    else p["default"]
                ]
                for i, p in enumerate(policies)
            },
        )
        for r in records
    ]
    reference = next(
        str(i) for i, p in enumerate(policies) if p["default"] == "0" and p["variant"] is None
    )
    selected = guarded_winner(cases, reference=reference, maximum_regression=maximum_regression)
    return policies[int(selected)]


if __name__ == "__main__":
    main()
