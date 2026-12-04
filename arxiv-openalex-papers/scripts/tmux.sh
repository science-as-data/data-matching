#!/usr/bin/env bash
# Start scripts/run.sh in a detached tmux session, logging to logs/<UTC stamp>.log.
#   bash scripts/tmux.sh            # start
#   tmux attach -t arxiv-openalex   # watch (detach with Ctrl-b d)
# The pane stays open after the pipeline ends and prints its exit status.
set -euo pipefail

session="${SESSION:-arxiv-openalex}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
mkdir -p "$root/logs"
log="$root/logs/$(date -u +%Y-%m-%dT%H%M%SZ).log"

if tmux has-session -t "$session" 2>/dev/null; then
    echo "tmux session '$session' already exists; attach with: tmux attach -t $session" >&2
    exit 1
fi

tmux new-session -d -s "$session" -c "$root" \
    "bash '$here/run.sh' '$log'; echo \"exit status \$?\" | tee -a '$log'; exec bash"
echo "started tmux session '$session'; log: $log"
echo "watch: tmux attach -t $session    or: tail -f '$log'"
