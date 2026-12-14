#!/bin/bash
# Entry point inside the agent box (#91): start the relay, run the self-test, then the program.
# The program runs only if the self-test passes. Arguments: the program and its arguments.
set -euo pipefail
export HOME="$BOX_HOME"
mkdir -p "$HOME" /box/out/work
python /box/code/relay.py --port 8765 --socket /box/sock/api.sock > /box/out/relay.log 2>&1 &
for _ in $(seq 50); do
  python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/_box/health', timeout=2)" \
    2>/dev/null && break
  sleep 0.2
done
# shellcheck disable=SC2086
python /box/code/selftest.py --data /box/data --lists /box/data/box_lists.json \
  --absent $BOX_ABSENT --out /box/out/selftest.json
cd /box/out/work
exec "$@"
