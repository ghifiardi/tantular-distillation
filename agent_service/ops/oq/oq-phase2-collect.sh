#!/bin/bash
# Phase 2: collect and analyze the OQ window. Writes <oq>/phase2-<stamp>/ (backup, isolated restore test, analysis)
# and one more power-log save in <oq>/pmset/. Does not restore the schedule: restoration is a separate step that
# runs whatever the analysis says (see the plan, §8). Any failing collection step stops the phase.
#   bash agent_service/ops/oq/oq-phase2-collect.sh
# Exit: 0 QUALIFIED · 1 a criterion FAILED · 3 insufficient evidence (no FAIL) · 2 execution error ·
#       other: the failing collection step's exit status.
set -u
. "$(cd "$(dirname "$0")" && pwd)/oq-common.sh"
[ -f "$OQ/window.json" ] || { echo "refusing: $OQ/window.json not found (no OQ window)" >&2; exit 2; }
stamp=$(date -u +%Y-%m-%dT%H-%M-%SZ)
D="$OQ/phase2-$stamp"
if [ -e "$D" ]; then echo "refusing: $D exists" >&2; exit 2; fi
mkdir -p "$D" "$OQ/pmset" && chmod 700 "$D" "$OQ/pmset" || exit 2
echo "Phase 2 folder: $D"

step window-status N "$here/oq-window.mjs" status --base "$BASE" --oq-dir "$OQ" --log "$LOG" --plist "$PLIST" || stop window-status $?
step pmset         N "$here/oq-capture-pmset.mjs" --out-dir "$OQ/pmset" --pmset-bin "$PMSET_BIN"   || stop pmset $?
step backup        N "$here/oq-backup.mjs" --state-dir "$STATE" --out "$D/backup"                 || stop backup $?
step restore       N "$here/oq-restore-verify.mjs" --backup "$D/backup" --port "$PORT" --live-state-dir "$STATE" || stop restore $?
set -- "$OQ"/pmset/pmset-*.txt
pm=(); for f in "$@"; do pm+=(--pmset "$f"); done
step analyze       N "$here/oq-analyze.mjs" --window "$OQ/window.json" "${pm[@]}" --drills "$OQ/drills" --backup "$D/backup" \
                     --base "$BASE" --state-dir "$STATE" --log "$LOG" --out "$D/analysis.json"
rc=$?
case $rc in
  0) echo "RESULT: OQ QUALIFIED" ;;
  1) echo "RESULT: OQ NOT QUALIFIED (a criterion FAILED)" ;;
  3) echo "RESULT: OQ NOT QUALIFIED (insufficient evidence; no criterion failed)" ;;
  *) stop analyze 2 "EXECUTION ERROR: the analysis did not complete; no result" ;;
esac
echo "result $rc" >>"$D/steps.txt"
echo "Next: restore the original schedule (plan §8, restoration), whatever the result."
exit $rc
