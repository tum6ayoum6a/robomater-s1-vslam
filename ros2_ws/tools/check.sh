#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
if [[ "${1:-sensors}" == stella ]]; then
  sha256sum --check assets.sha256
fi
exec tools/limited_run.sh /usr/bin/python3 tools/run_checks.py "${1:-sensors}"
