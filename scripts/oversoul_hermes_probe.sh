#!/usr/bin/env bash
# ExecStartPost health probe for oversoul-hermes.service (Axiom VIII).
# Asserts: main process alive AND gateway_state.json reports running with
# a matching PID. A green unit with a dead daemon is structurally impossible.
set -u
sleep 10
kill -0 "$MAINPID" || exit 1
exec /opt/living_temple/hermes-agent-main/venv/bin/python - "$MAINPID" <<'PYEOF'
import json, os, sys
state_path = os.path.expanduser("~/.hermes/gateway_state.json")
try:
    d = json.load(open(state_path))
except Exception:
    sys.exit(1)
ok = d.get("gateway_state") == "running" and d.get("pid") == int(sys.argv[1])
sys.exit(0 if ok else 1)
PYEOF
