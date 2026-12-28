#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
llama=$(cd "${1:-$HOME/llama-freeane-ios}" && pwd)
flags=(-G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_SYSTEM_PROCESSOR=arm64
       -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0)
cmake -S . -B .ci/ios "${flags[@]}" -DBUILD_TESTING=OFF \
    -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO -DCMAKE_INSTALL_PREFIX="$PWD/.ci/prefix"
cmake --build .ci/ios --config Release --target install
project=.ci/phone
if [[ -n ${PROBE_DIR:-} ]]; then project=.ci/phone-probe; fi
cmake -S ios -B "$project" "${flags[@]}" -DLLAMA="$llama" -DPROBE_DIR:PATH="${PROBE_DIR:-}" \
    -DANECIR:BOOL="${ANECIR:-OFF}" -DTEST_MIL:BOOL="${TEST_MIL:-OFF}" -DIR_ROWS="${IR_ROWS:-32}" \
    -DBUNDLE_ID="${BUNDLE_ID:-org.freeane.research}" -Dfreeane_DIR="$PWD/.ci/prefix/lib/cmake/freeane"
xcodebuild -project "$project/FreeANEPhone.xcodeproj" -target FreeANEPhone \
    -configuration Release -sdk iphoneos -jobs 4 CODE_SIGNING_ALLOWED=NO build
if [[ -n ${PROBE_DIR:-} ]]; then
    test -f "$project/Release-iphoneos/FreeANEPhone.app/projection.mlmodelc/model.espresso.net"
fi
