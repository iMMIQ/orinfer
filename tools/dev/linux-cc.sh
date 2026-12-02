#!/usr/bin/env bash
# Linux C-driver linker wrapper for Cargo.
# Selects a safe LLVM lld (preferring rustc's bundled rust-lld, then a
# non-Ascend/non-BiSheng system ld.lld) so CANN's BiSheng ld.lld in PATH never
# hijacks or hangs Rust links, with clean fallback to the default system linker.
set -euo pipefail

cc_bin=${ORINFER_LINKER_CC:-cc}

if [[ ${ORINFER_USE_LLD:-1} == 0 ]]; then
    exec "$cc_bin" "$@"
fi
if [[ -n ${ORINFER_LINKER:-} ]]; then
    exec "$cc_bin" "-fuse-ld=${ORINFER_LINKER}" "$@"
fi

# 1. Prefer rustc's bundled LLVM rust-lld (matches pinned rust-toolchain.toml,
#    immune to CANN/BiSheng ld.lld earlier in PATH, needs no host lld package).
if command -v rustc >/dev/null 2>&1; then
    sysroot=$(rustc --print sysroot 2>/dev/null || true)
    host=$(rustc -vV 2>/dev/null | sed -n 's/^host: //p')
    if [[ -n $sysroot && -n $host && -x "$sysroot/lib/rustlib/$host/bin/gcc-ld/ld.lld" ]]; then
        exec "$cc_bin" "-B$sysroot/lib/rustlib/$host/bin/gcc-ld" -fuse-ld=lld "$@"
    fi
fi

# 2. Otherwise search PATH for a non-Ascend/non-BiSheng ld.lld.
IFS=':' read -r -a path_dirs <<< "${PATH:-}"
for dir in "${path_dirs[@]}"; do
    [[ -n $dir ]] || continue
    cand="$dir/ld.lld"
    [[ -x $cand && ! -d $cand ]] || continue
    resolved=$(readlink -f "$cand" 2>/dev/null || printf '%s' "$cand")
    case "$cand:$resolved" in
        */Ascend/*|*bisheng_compiler*|*ccec_compiler*) continue ;;
    esac
    exec "$cc_bin" "-B$dir" -fuse-ld=lld "$@"
done

# 3. Clean fallback to the default system linker (ld.bfd / ld.gold).
exec "$cc_bin" "$@"
