"""Static offline source dependencies; imports never execute during discovery."""

from orinfer_build.common.paths import ROOT


import ast
from functools import lru_cache
import hashlib
from pathlib import Path

from orinfer_build.common.files import source_hash


@lru_cache(maxsize=2048)
def _parsed_dependencies(content_digest, text, name, is_package):
    imports = []
    headers = []
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "COMPONENT_HEADERS"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, (tuple, list)) or not all(isinstance(p, str) for p in value):
                raise ValueError(f"{name}: COMPONENT_HEADERS must be a sequence of relative paths")
            headers.extend(value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = name.split(".") if is_package else name.split(".")[:-1]
                parent = package[: len(package) - node.level + 1]
                base = (
                    ".".join([*parent, *node.module.split(".")])
                    if node.module
                    else ".".join(parent)
                )
            else:
                base = node.module or ""
            imports.append(base)
            imports.extend(base + "." + a.name for a in node.names)
    return tuple(imports), tuple(headers)


def module_path(name, root=ROOT):
    base = Path(root) / ("python" if name.startswith("orinfer_build.") else "")
    path = base.joinpath(*name.split("."))
    for candidate in [path.with_suffix(".py"), path / "__init__.py"]:
        if candidate.is_file():
            return candidate
    return None


def source_closure(modules, root=ROOT):
    root_path = Path(root).resolve()
    pending, seen, paths = list(modules), set(), set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = module_path(name, root)
        if path is None:
            continue
        paths.add(path)
        raw = path.read_bytes()
        digest = hashlib.blake2b(raw, digest_size=16).digest()
        imports, headers = _parsed_dependencies(
            digest, raw.decode(), name, path.name == "__init__.py"
        )
        pending.extend(imports)
        for rel in headers:
            header = (Path(root) / rel).resolve(strict=True)
            if not header.is_relative_to(root_path):
                raise ValueError(f"{name}: COMPONENT_HEADERS escapes repository root: {rel}")
            paths.add(Path(root) / rel)
    return sorted(paths)


def component_identity(modules, *, extra=(), root=ROOT):
    return source_hash(root, [*source_closure(modules, root), *extra])
