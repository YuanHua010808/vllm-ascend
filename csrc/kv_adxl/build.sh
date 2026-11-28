#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
sdk=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.1}
arch=$(uname -m)
incs=()
libs=()
support=()
headers=()
libdirs=()
for d in "$sdk/include" "$sdk/$arch-linux/include"; do
    for h in "$d" "$d/experiment" "$d/experiment/metadef" "$d/experiment/runtime"; do
        if [[ -d "$h" ]]; then incs+=("-I$h"); headers+=("$h"); fi
    done
done
for d in "$sdk/lib64" "$sdk/$arch-linux/lib64"; do
    if [[ -d "$d" ]]; then libs+=("-L$d" "-Wl,-rpath,$d"); libdirs+=("$d"); fi
done
for lib in graph_base metadef ge_common graph; do
    for d in "${libdirs[@]}"; do
        if [[ -f "$d/lib$lib.so" ]]; then support+=("-l$lib"); break; fi
    done
done
tmp=$(mktemp ./libtp_adxl.XXXXXX)
trap 'rm -f "$tmp"' EXIT
: > build-last.log
for api in adxl hixl; do
    header=adxl/adxl_engine.h
    candidates=(llm_datadist cann_hixl adxl)
    options=()
    if [[ "$api" == hixl ]]; then
        header=hixl/hixl.h
        candidates=(cann_hixl)
        options=(-DKV_USE_HIXL)
    fi
    found=0
    for h in "${headers[@]}"; do
        if [[ -f "$h/$header" ]]; then found=1; break; fi
    done
    if [[ "$found" == 0 ]]; then echo "Missing $header in $sdk" >>build-last.log; continue; fi
    for lib in "${candidates[@]}"; do
        for abi in 1 0; do
            if "${CXX:-g++}" -std=c++17 -O2 -fPIC -shared "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
                "${options[@]}" "${incs[@]}" bridge.cpp "${libs[@]}" "-l$lib" -lascendcl \
                -Wl,--as-needed "${support[@]}" -Wl,-z,defs -o "$tmp" 2>>build-last.log &&
                python3 -S -c 'import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); [getattr(lib,k) for k in ("kv_error","kv_open","kv_read","kv_connect","kv_close")]; assert lib.kv_abi_version()==1' "$PWD/${tmp#./}" 2>>build-last.log; then
                chmod 755 "$tmp"
                mv -f "$tmp" libtp_adxl.so
                echo "Built $PWD/libtp_adxl.so using $header + lib$lib, C++ ABI=$abi"
                exit 0
            fi
        done
    done
done
cat build-last.log >&2
exit 1
