#!/usr/bin/env bash
# One loop iteration by a fresh headless Claude Code run (loop/PROMPT.md). The queue runs it after each batch.
#   loop/iterate.sh [--supervised]
# Unattended only when loop/OBJECTIVE.md says "status: approved"; a STOP line in loop/NOTES.md ends the loop;
# at most LOOP_PER_DAY iterations a day (default 16), each capped at LOOP_BUDGET_USD (default 5) of API use.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if grep -qx "STOP" loop/NOTES.md; then echo "STOP in loop/NOTES.md"; exit 0; fi
python3 loop/check_locked.py
mode=supervised
if grep -qx "status: approved" loop/OBJECTIVE.md && [ "${1:-}" != --supervised ]; then mode=unattended; fi
mkdir -p logs/loop/iterations loop/proposals
today=$(find logs/loop/iterations -name 'it*.log' -newermt "$(date +%F)" | wc -l)
if [ "$today" -ge "${LOOP_PER_DAY:-16}" ]; then echo "daily limit reached ($today)"; exit 0; fi
id=$(python3 loop/enqueue.py next-id)
isaac="$(cd ../.. && pwd)/.venv/bin/python"  # has Warp and USD, which the expert probes need
# This computer has no git identity: commit as the author of the last commit, or git may refuse the loop's commits.
GIT_AUTHOR_NAME=$(git log -1 --format=%an) GIT_AUTHOR_EMAIL=$(git log -1 --format=%ae)
export GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
# The probes in loop/tools run for 2 to 20 minutes, past the Bash tool's usual limit.
export BASH_DEFAULT_TIMEOUT_MS=1800000 BASH_MAX_TIMEOUT_MS=3600000
echo "$(date '+%F %T') $id ($mode)"
# Edit and Write rights: the loop's own notes, plus what loop/task.json lists as editable (a folder: anything in it).
mapfile -t editable < <(python3 -c '
import json
for path in json.load(open("loop/task.json"))["editable"]:
    pattern = path + "**" if path.endswith("/") else path
    print(f"Edit({pattern})"); print(f"Write({pattern})")')
claude -p "$(cat loop/PROMPT.md)

Mode: $mode. Your iteration id: $id. Today: $(date +%F). Isaac Python: $isaac" \
  --permission-mode dontAsk --no-session-persistence --output-format text --max-budget-usd "${LOOP_BUDGET_USD:-5}" \
  --allowedTools "Read" "Glob" "Grep" \
    "Edit(loop/LEDGER.md)" "Write(loop/proposals/**)" "${editable[@]}" \
    "Bash(python3 loop/check_locked.py)" "Bash(python3 loop/enqueue.py *)" \
    "Bash(python3 loop/preflight.py)" "Bash($isaac loop/tools/*)" \
    "Bash(training/.venv/bin/python loop/report.py *)" "Bash(training/.venv/bin/python loop/tools/*)" \
    "Bash(git status*)" "Bash(git diff*)" "Bash(git log*)" "Bash(git show*)" "Bash(git add *)" \
    "Bash(git commit *)" "Bash(git revert --no-edit *)" \
    "Bash(ls *)" "Bash(cat *)" "Bash(head *)" "Bash(tail *)" "Bash(wc *)" \
  --disallowedTools "WebFetch" "WebSearch" "Agent" "Bash(git push*)" "Bash(ssh*)" "Bash(scp*)" "Bash(rm *)" \
    "Bash(curl*)" "Bash(git reset*)" "Bash(git checkout*)" \
  > "logs/loop/iterations/$id.log" 2>&1
echo "$(date '+%F %T') $id done: logs/loop/iterations/$id.log"
