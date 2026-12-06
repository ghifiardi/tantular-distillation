#!/bin/sh
# Renders a per-user launchd LaunchAgent plist for the agent service (to stdout).
# Nothing is installed by this script. See agent_service/ops/README.md for the install commands.
# Overridable: NODE, STATE_DIR, LOG_DIR, CLIENTS_FILE, SCHEDULES_FILE (path, or "none" to disable), PORT, TICK_SECONDS, LABEL.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$here/../.." && pwd)
LABEL=${LABEL:-com.tantular.virtual-office}
NODE=${NODE:-$(command -v node)}
BASE=${BASE:-$HOME/.tantular-virtual-office}
STATE_DIR=${STATE_DIR:-$BASE/state}
LOG_DIR=${LOG_DIR:-$BASE/logs}
CLIENTS_FILE=${CLIENTS_FILE:-$HOME/.tantular-virtual-office-demo/clients.json}
SCHEDULES_FILE=${SCHEDULES_FILE:-$BASE/schedules.json}
PORT=${PORT:-8796}
TICK_SECONDS=${TICK_SECONDS:-30}
if [ "$SCHEDULES_FILE" = none ]; then echo "note: scheduling disabled (SCHEDULES_FILE=none)." >&2; elif [ ! -f "$SCHEDULES_FILE" ]; then echo "note: $SCHEDULES_FILE not found; scheduling disabled." >&2; fi
[ -f "$CLIENTS_FILE" ] || echo "warning: $CLIENTS_FILE not found; every request will get 401 until it exists." >&2
esc() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/"/\&quot;/g' -e "s/'/\&apos;/g"; }
kv() { printf '    <key>%s</key><string>%s</string>\n' "$1" "$(esc "$2")"; }
cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$(esc "$LABEL")</string>
  <key>ProgramArguments</key>
  <array>
    <string>$(esc "$NODE")</string>
    <string>$(esc "$REPO_ROOT/agent_service/ops/supervise.mjs")</string>
  </array>
  <key>WorkingDirectory</key><string>$(esc "$REPO_ROOT")</string>
  <key>EnvironmentVariables</key>
  <dict>
$(kv AGENT_STATE_DIR "$STATE_DIR")
$(kv AGENT_CLIENTS_FILE "$CLIENTS_FILE")
$(kv AGENT_TASKS_PORT "$PORT")
$(kv WORKFLOW_INFERENCE_MAX_REQUESTS 0)
$(if [ "$SCHEDULES_FILE" != none ] && [ -f "$SCHEDULES_FILE" ]; then kv WORKFLOW_SCHEDULES_FILE "$SCHEDULES_FILE"; fi)
$(kv WORKFLOW_SCHEDULER_TICK_SECONDS "$TICK_SECONDS")
$(kv PATH /usr/bin:/bin:/usr/sbin:/sbin)
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>ExitTimeOut</key><integer>30</integer>
  <key>AbandonProcessGroup</key><false/>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$(esc "$LOG_DIR/service.log")</string>
  <key>StandardErrorPath</key><string>$(esc "$LOG_DIR/service.log")</string>
</dict>
</plist>
EOF
