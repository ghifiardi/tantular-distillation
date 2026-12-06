# Shared by the OQ phase scripts (bash). No pipelines: each step's output goes to a file first and is then
# shown, so the step's own exit status is what gets recorded and acted on (a `| tee` would hide it).
here=$(cd "$(dirname "$0")" && pwd)
NODE=${NODE:-node}
BASE=${OQ_BASE:-$HOME/.tantular-virtual-office}
OQ=${OQ_DIR:-$BASE/oq}
STATE=${OQ_STATE_DIR:-$BASE/state}
LOG=${OQ_LOG:-$BASE/logs/service.log}
CHECK=${OQ_CHECK_SCRIPT:-$here/../check-launchd.mjs}
PMSET_BIN=${OQ_PMSET_BIN:-pmset}
PORT=${OQ_RESTORE_PORT:-8795}
PLIST=${OQ_PLIST:-$HOME/Library/LaunchAgents/com.tantular.virtual-office.plist}
N() { "$NODE" --disable-warning=ExperimentalWarning "$@"; }
# step NAME CMD...  → runs CMD with output in $D/NAME.txt, shows it, appends "NAME <exit>" to $D/steps.txt, returns the exit.
step() {
  name=$1; shift
  echo "== $name"
  "$@" >"$D/$name.txt" 2>&1; rc=$?
  cat "$D/$name.txt"
  echo "$name $rc" >>"$D/steps.txt"
  return $rc
}
stop() { # stop STEP EXIT [MESSAGE]: record and exit; later steps are not run
  echo "STOPPED at $1 (exit $2)${3:+: $3}. Later steps were not run." | tee -a "$D/steps.txt" >&2
  exit "$2"
}
fingerprint() { # the installation files Phase 0 must leave unchanged
  for f in "$BASE/schedules.json" "$PLIST" "$BASE/check-last.json"; do
    if [ -f "$f" ]; then shasum -a 256 "$f"; else echo "absent  $f"; fi
  done
}
