#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
modules=(csrc/third_party/{atomic_queue,dlpack,pybind11})
if [[ $(uname -s) == Linux ]]; then
    modules+=(csrc/third_party/{libaio,liburing})
fi

set -x
git submodule sync -- "${modules[@]}"
git submodule update --init -- "${modules[@]}"
