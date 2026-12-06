#!/bin/bash
# Phase 0: baseline collection and isolated restore test. Not read-only: it writes a new folder
# <oq>/phase0-<stamp>/ (launchd check output with its OWN approval memo, a backup, a power-log save, the analysis)
# and starts a throwaway service on 127.0.0.1:8795 from a scratch copy of the backup. It does not change the
# installed service, its schedule, plist, state, or its check baseline (<base>/check-last.json): those are
# fingerprinted before and after. Any failing step stops the phase; later steps are not run.
#   bash agent_service/ops/oq/oq-phase0.sh
# Exit: 0 complete (the analysis reporting insufficient evidence is expected here) · 1 a check failed ·
#       2 execution error · other: the failing step's exit status.
set -u
. "$(cd "$(dirname "$0")" && pwd)/oq-common.sh"
stamp=$(date -u +%Y-%m-%dT%H-%M-%SZ)
D="$OQ/phase0-$stamp"
if [ -e "$D" ]; then echo "refusing: $D exists" >&2; exit 2; fi
mkdir -p "$D" && chmod 700 "$OQ" "$D" || { echo "cannot create $D" >&2; exit 2; }
echo "Phase 0 folder: $D"
fingerprint >"$D/installation-before.sha256" || stop fingerprint 2

step check      N "$CHECK" --base "$BASE" --state-dir "$STATE" --log "$LOG" --memo "$D/check-memo.json" || stop check $?
step backup     N "$here/oq-backup.mjs" --state-dir "$STATE" --out "$D/backup"                     || stop backup $?
step restore    N "$here/oq-restore-verify.mjs" --backup "$D/backup" --port "$PORT" --live-state-dir "$STATE" || stop restore $?
step pmset      N "$here/oq-capture-pmset.mjs" --out-dir "$D" --pmset-bin "$PMSET_BIN"             || stop pmset $?
step analyze    N "$here/oq-analyze.mjs" --base "$BASE" --state-dir "$STATE" --log "$LOG" --pmset "$(ls "$D"/pmset-*.txt | head -1)" --backup "$D/backup" --out "$D/analysis.json"
rc=$?
case $rc in
  0|3) echo "analysis: exit $rc ($([ $rc = 3 ] && echo 'insufficient evidence, expected for a baseline' || echo 'all criteria pass'))" ;;
  1)   stop analyze 1 "a criterion FAILED on the baseline state" ;;
  *)   stop analyze 2 "EXECUTION ERROR: the analysis did not complete" ;;
esac

fingerprint >"$D/installation-after.sha256" || stop fingerprint 2
if ! cmp -s "$D/installation-before.sha256" "$D/installation-after.sha256"; then
  diff "$D/installation-before.sha256" "$D/installation-after.sha256"; stop fingerprint 1 "installation files changed during Phase 0"
fi
echo "installation unchanged (schedules.json, plist, check-last.json)" | tee -a "$D/steps.txt"
echo "PHASE 0 COMPLETE: $D" | tee -a "$D/steps.txt"
