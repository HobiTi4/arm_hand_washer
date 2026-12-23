#!/usr/bin/env bash
# Install the synced Claude Code state for arm_hand_washer on this machine.
# Usage: ./restore.sh /path/to/arm_hand_washer
#   settings.local.json -> <repo>/.claude/settings.local.json   (/home/<user> paths of the other laptops rewritten to this $HOME)
#   memory/*.md         -> ~/.claude/projects/<repo path with non-alphanumerics as '-'>/memory/
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "${1:?usage: $0 /path/to/arm_hand_washer}" && pwd)"
[ -d "$repo/.git" ] || { echo "not a git repo: $repo" >&2; exit 1; }

mkdir -p "$repo/.claude"
if [ -f "$repo/.claude/settings.local.json" ]; then
    cp "$repo/.claude/settings.local.json" "$repo/.claude/settings.local.json.bak"
    echo "backup: $repo/.claude/settings.local.json.bak"
fi
sed -E "s#/home/(masar|logi)#${HOME}#g" "$here/settings.local.json" > "$repo/.claude/settings.local.json"
echo "rules:  $repo/.claude/settings.local.json"

mem="$HOME/.claude/projects/$(printf '%s' "$repo" | sed 's/[^A-Za-z0-9]/-/g')/memory"
mkdir -p "$mem"
cp "$here"/memory/*.md "$mem"/
echo "memory: $mem"
echo "Done. Start Claude Code in $repo and read SESSION_NOTES.md from this branch to pick up the work."
