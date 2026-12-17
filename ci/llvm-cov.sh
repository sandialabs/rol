#!/usr/bin/env bash
set -euo pipefail

llvm_profdata_exe=${1}
build_dir=${2}
source_dir=${3}
report_dir=${4}

ctest --test-dir "${build_dir}" --show-only=json-v1 > ctest-manifest.json

mapfile -t binaries < <(
    jq -r '[.tests[].command[0] // empty] | unique[]' \
        ctest-manifest.json
)

if ((${#binaries[@]} == 0)); then
    echo "No test executables found" >&2
    exit 1
fi

llvm_cov_binary_args=()
for binary in "${binaries[@]:1}"; do
    llvm_cov_binary_args+=(--llvm-cov-binary "$binary")
done

gcovr -j16 --root ${source_dir} \
      --llvm-profdata-executable ${llvm_profdata_exe} \
      "${llvm_cov_binary_args[@]}" \
      --xml-pretty \
      --cobertura ${report_dir}/coverage.xml \
      --html-details ${report_dir}/coverage.html \
      --print-summary \
      --merge-mode-functions=merge-use-line-min \
      --exclude-throw-branches \
      ${build_dir}
