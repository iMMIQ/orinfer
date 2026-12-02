"""Raise Flash Next mixed causal segment capacity from 512 to 1024 rows.

All causal_rows/target/* kernels are symbolic in `rows` with zero hardcoded 512
row bounds, and every workspace and FlashMixed_* boundary buffer is already
sized for at least 1024 rows (4096 for scratch arenas). Upgrading segment_tokens
to 1024 requires zero additional VRAM and unlocks single-pass Mixed prefill+decode
for 513..1024-token prompts.
"""


def _eval_expr(expr, rows):
    op = expr["op"]
    if op == "constant":
        return expr["value"]
    if op == "rows":
        return rows
    if op == "add":
        return _eval_expr(expr["lhs"], rows) + _eval_expr(expr["rhs"], rows)
    if op == "subtract":
        return _eval_expr(expr["lhs"], rows) - _eval_expr(expr["rhs"], rows)
    if op == "multiply":
        return _eval_expr(expr["lhs"], rows) * _eval_expr(expr["rhs"], rows)
    if op == "divide":
        return _eval_expr(expr["lhs"], rows) // _eval_expr(expr["rhs"], rows)
    if op == "minimum":
        return min(_eval_expr(expr["lhs"], rows), _eval_expr(expr["rhs"], rows))
    if op == "maximum":
        return max(_eval_expr(expr["lhs"], rows), _eval_expr(expr["rhs"], rows))
    raise ValueError(f"Unsupported dynamic launch expression op: {op}")


def _resize_kernel(kernel, launch, new_cap):
    launch["capacity"] = new_cap
    kernel["grid"] = [_eval_expr(dim, new_cap) for dim in launch["grid"]]
    for arg in launch["arguments"]:
        idx = arg["index"]
        val = _eval_expr(arg["value"], new_cap)
        if kernel["args"][idx]["kind"] != "i32":
            raise ValueError(f"Expected i32 dynamic arg at {idx} on {kernel['name']}")
        kernel["args"][idx]["value"] = val


def publish(data, package, manifest, target_segment_tokens=1024):
    if target_segment_tokens not in (512, 1024):
        raise ValueError(f"Unsupported mixed segment capacity: {target_segment_tokens}")

    for container in (manifest, data["metadata"]):
        layout = container.get("batch_layout")
        if not layout or not layout.get("profiles"):
            raise ValueError("Missing Flash batch_layout profiles")
        layout["segment_tokens"] = target_segment_tokens
        layout["profiles"] = {str(target_segment_tokens): "flash_recurrent"}
        prep = layout.get("preparation_programs")
        if prep is not None:
            for old_key in [k for k in list(prep) if k != "1"]:
                prep.pop(old_key, None)
            prep[str(target_segment_tokens)] = "causal_rows/target/layer3/private"
        kv = container.get("kv_cache")
        if kv and "causal_rows/target/layer3/private" in kv.get("growth", {}):
            kv["growth"]["causal_rows/target/layer3/private"]["tokens"] = target_segment_tokens

    kernels = {k["name"]: k for k in package["kernels"]}
    launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}
    table = data["metadata"].get("packet_table")
    if table is None and data["metadata"].get("mtp"):
        table = data["metadata"]["mtp"].get("packet_table")
    table_kernels = table["kernels"] if table else {}

    updated = 0
    for name, kernel in kernels.items():
        if not name.startswith("causal_rows/target/") or "/rows/" in name or "/choice/" in name:
            continue
        launch = launches.get(name)
        if launch is None:
            continue
        if launch["capacity"] != target_segment_tokens:
            _resize_kernel(kernel, launch, target_segment_tokens)
            alias = table_kernels.get(name)
            if alias and alias in kernels and alias in launches:
                _resize_kernel(kernels[alias], launches[alias], target_segment_tokens)
            updated += 1
    return updated
