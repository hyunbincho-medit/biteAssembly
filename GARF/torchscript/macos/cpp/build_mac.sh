#!/bin/sh
# GARF macOS C++ 예제 빌드 (T-019). 사용: build_mac.sh <LibTorch 폴더> [빌드 폴더]
#   LibTorch 폴더 예: ~/libtorch (공식 libtorch-macos-arm64-2.8.0.zip) 또는 <python>/site-packages/torch
set -e
LT="${1:?LibTorch 폴더를 지정하세요}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${2:-$HERE/build}"
cmake -S "$HERE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$LT/share/cmake"
cmake --build "$BUILD" -j
echo "빌드 결과: $BUILD/garf_infer_mac"
