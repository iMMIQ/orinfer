"""Static offline source dependencies; imports never execute during discovery."""

from orinfer_build.common.paths import ROOT


import ast
from functools import lru_cache
import hashlib
from pathlib import Path

from orinfer_build.common.files import source_hash


@lru_cache(maxsize=2048)
def _parsed_imports(content_digest, text, name, is_package):
    results = []
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            results.extend(a.name for a in node.names)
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
            results.append(base)
            results.extend(base + "." + a.name for a in node.names)
    return tuple(results)


def module_path(name, root=ROOT):
    base = Path(root) / ("python" if name.startswith("orinfer_build.") else "")
    path = base.joinpath(*name.split("."))
    for candidate in [path.with_suffix(".py"), path / "__init__.py"]:
        if candidate.is_file():
            return candidate
    return None


def source_closure(modules, root=ROOT):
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
        pending.extend(_parsed_imports(digest, raw.decode(), name, path.name == "__init__.py"))
    return sorted(paths)


def component_identity(modules, *, extra=(), root=ROOT):
    return source_hash(root, [*source_closure(modules, root), *extra])
