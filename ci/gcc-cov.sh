#!/usr/bin/env bash
set -euo pipefail

gcov_exe=${1}
build_dir=${2}
source_dir=${3}
report_dir=${4}

gcovr -j16 --root ${source_dir} \
      --gcov-executable ${gcov_exe} \
      --decisions \
      --xml-pretty \
      --cobertura ${report_dir}/coverage.xml \
      --html-details ${report_dir}/coverage.html \
      --print-summary \
      --merge-mode-functions=merge-use-line-min \
      --exclude-throw-branches \
      --exclude-unreachable-branches \
      --exclude '.*example/.*' \
      --exclude '.*test/.*' \
      --exclude '.*pugixml-src/.*' \
      ${build_dir}
