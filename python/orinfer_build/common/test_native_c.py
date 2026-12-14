"""CPU tests for hash-cached offline C11 helper compilation."""

import ctypes
from pathlib import Path
import tempfile
import unittest

from orinfer_build.common.native_c import load_shared_c


class NativeCHelperTests(unittest.TestCase):
    def test_load_shared_c_caches_by_source_and_extra_header_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            header = root / "scale.h"
            source = root / "add.c"
            header.write_text("#define ORINFER_TEST_ADD 3\n")
            source.write_text(
                '#include "scale.h"\nint orinfer_test_add(int x) { return x + ORINFER_TEST_ADD; }\n'
            )

            lib1 = load_shared_c(source, cache, prefix="add", openmp=False, extra_sources=(header,))
            fn1 = lib1.orinfer_test_add
            fn1.argtypes = [ctypes.c_int]
            fn1.restype = ctypes.c_int
            self.assertEqual(fn1(4), 7)

            header.write_text("#define ORINFER_TEST_ADD 10\n")
            lib2 = load_shared_c(source, cache, prefix="add", openmp=False, extra_sources=(header,))
            fn2 = lib2.orinfer_test_add
            fn2.argtypes = [ctypes.c_int]
            fn2.restype = ctypes.c_int
            self.assertEqual(fn2(4), 14)
            self.assertEqual(len(list(cache.glob("add-*.so"))), 2)
