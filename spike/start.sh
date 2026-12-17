#!/bin/sh
# usage: ARGS="arguments of the script" sh start.sh script.py logname [uv packages...]
cd "$HOME/incubator-spikes/plate-flaws" || exit 1
export PATH="$HOME/.local/bin:$PATH"
script=$1; log=$2; shift 2
with=""; for p in "$@"; do with="$with --with $p"; done
nohup nice uv run --index https://download.pytorch.org/whl/cpu $with python3 $script $ARGS > "$log" 2>&1 &
echo started $!
