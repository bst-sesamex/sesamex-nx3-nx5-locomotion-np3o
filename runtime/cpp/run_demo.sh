#!/bin/sh
# Usage: sh run_demo.sh [a1000|c1200|-A1000|-C1200]
# Runs the NP3O Go2 policy over ../../test_data/sample_windows.txt (100 closed-loop observation windows), prints the
# first raw action and post-warmup timing medians (pre / inference / post / total), writes
# ../../test_data/np3o-go2-policy_inferresult.jpg (c1200) or np3o-go2-policy-a1000_inferresult.jpg (a1000).
set -e
cd "$(dirname "$0")"
CHIP=$(echo "${1:-c1200}" | tr '[:upper:]' '[:lower:]' | sed 's/^-//')
case "$CHIP" in
  a1000|c1200) ;;
  *) echo "usage: sh run_demo.sh [a1000|c1200]" >&2; exit 1 ;;
esac
if [ -n "${BSNN_ROOT:-}" ]; then
  export LD_LIBRARY_PATH="$BSNN_ROOT/lib:$LD_LIBRARY_PATH"
fi
V=np3o-go2-policy
if [ "$CHIP" = "a1000" ]; then
  OUT="../../test_data/${V}-a1000_inferresult.jpg"
else
  OUT="../../test_data/${V}_inferresult.jpg"
fi
"./build-$CHIP/np3o_policy" -m "../../model/$CHIP/$V-$CHIP/$V.meta" --list ../../test_data/sample_windows.txt \
  -o "$OUT" -w 10 -l 3
