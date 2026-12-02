"""Linux Cargo linker wrapper avoids CANN BiSheng ld.lld and falls back safely."""

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / "tools/dev/linux-cc.sh"


def _make_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class LinuxLinkerWrapperTests(unittest.TestCase):
    def _run_wrapper(self, env_path: list[Path], extra_env: dict[str, str], args: list[str]):
        with tempfile.TemporaryDirectory() as tmp:
            stub_dir = Path(tmp) / "stub"
            fake_cc = _make_executable(
                stub_dir / "fake-cc",
                "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n",
            )
            env = {
                "PATH": ":".join(str(p) for p in [*env_path, Path("/usr/bin"), Path("/bin")]),
                "ORINFER_LINKER_CC": str(fake_cc),
                **extra_env,
            }
            out = subprocess.check_output([str(WRAPPER), *args], env=env, text=True)
            return json.loads(out)

    def test_prefers_rust_lld_even_when_cann_bisheng_lld_is_first_in_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cann_bin = root / "Ascend/cann-9.2.0/bin"
            _make_executable(cann_bin / "ld.lld", "#!/bin/sh\nexit 1\n")

            sysroot = root / "sysroot"
            gcc_ld = sysroot / "lib/rustlib/aarch64-unknown-linux-gnu/bin/gcc-ld"
            _make_executable(gcc_ld / "ld.lld", "#!/bin/sh\nexit 0\n")

            rust_bin = root / "rust/bin"
            _make_executable(
                rust_bin / "rustc",
                f"#!/bin/sh\n"
                f'if [ "$1" = "--print" ]; then echo "{sysroot}"; exit 0; fi\n'
                f'echo "host: aarch64-unknown-linux-gnu"\n',
            )

            argv = self._run_wrapper([cann_bin, rust_bin], {}, ["-o", "out.bin", "a.o"])
            self.assertEqual(argv, [f"-B{gcc_ld}", "-fuse-ld=lld", "-o", "out.bin", "a.o"])

    def test_skips_ascend_and_bisheng_lld_in_path_and_picks_safe_system_lld(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bisheng_real = _make_executable(
                root / "opt/tools/bisheng_compiler/bin/ld.lld", "#!/bin/sh\nexit 1\n"
            )
            cann_bin = root / "Ascend/cann-9.2.0/bin"
            cann_bin.mkdir(parents=True)
            (cann_bin / "ld.lld").symlink_to(bisheng_real)

            alias_bin = root / "alias/bin"
            alias_bin.mkdir(parents=True)
            (alias_bin / "ld.lld").symlink_to(bisheng_real)

            llvm_bin = root / "xclang/bin"
            _make_executable(llvm_bin / "ld.lld", "#!/bin/sh\nexit 0\n")

            # Use a fake rustc without gcc-ld so PATH search is exercised.
            rust_bin = root / "rust/bin"
            _make_executable(
                rust_bin / "rustc",
                f'#!/bin/sh\nif [ "$1" = "--print" ]; then echo "{root}/empty"; exit 0; fi\n'
                f'echo "host: aarch64-unknown-linux-gnu"\n',
            )

            argv = self._run_wrapper([cann_bin, alias_bin, llvm_bin, rust_bin], {}, ["a.o"])
            self.assertEqual(argv, [f"-B{llvm_bin}", "-fuse-ld=lld", "a.o"])

    def test_falls_back_to_default_linker_when_only_bisheng_lld_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cann_bin = root / "Ascend/cann-9.2.0/bin"
            _make_executable(cann_bin / "ld.lld", "#!/bin/sh\nexit 1\n")

            rust_bin = root / "rust/bin"
            _make_executable(
                rust_bin / "rustc",
                f'#!/bin/sh\nif [ "$1" = "--print" ]; then echo "{root}/empty"; exit 0; fi\n'
                f'echo "host: aarch64-unknown-linux-gnu"\n',
            )
            # Only search our temporary directories plus minimal bin without system ld.lld.
            safe_sys = root / "sysbin"
            safe_sys.mkdir()
            for tool in ("bash", "sed", "readlink"):
                for candidate in (Path("/usr/bin") / tool, Path("/bin") / tool):
                    if candidate.exists():
                        (safe_sys / tool).symlink_to(candidate)
                        break

            fake_cc = _make_executable(
                root / "fake-cc",
                f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n",
            )
            env = {
                "PATH": f"{cann_bin}:{rust_bin}:{safe_sys}",
                "ORINFER_LINKER_CC": str(fake_cc),
            }
            out = subprocess.check_output([str(WRAPPER), "-o", "app", "main.o"], env=env, text=True)
            self.assertEqual(json.loads(out), ["-o", "app", "main.o"])

    def test_explicit_linker_overrides_bypass_lld_detection(self):
        self.assertEqual(
            self._run_wrapper([], {"ORINFER_USE_LLD": "0"}, ["a.o"]),
            ["a.o"],
        )
        self.assertEqual(
            self._run_wrapper([], {"ORINFER_LINKER": "bfd"}, ["a.o"]),
            ["-fuse-ld=bfd", "a.o"],
        )
        self.assertTrue(os.access(WRAPPER, os.X_OK))


if __name__ == "__main__":
    unittest.main()
