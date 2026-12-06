#!/bin/sh
# Wrapper: run the read-only launchd verification without Node's experimental-SQLite warning.
here=$(cd "$(dirname "$0")" && pwd)
exec node --disable-warning=ExperimentalWarning "$here/check-launchd.mjs" "$@"
