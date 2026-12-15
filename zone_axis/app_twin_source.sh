#!/bin/zsh
# Make the Microscopy Hackathon 3 app run the TEM twin from our EDMORE clone (~/mlm3/EDMORE) instead of its bundled copy.
#
#   ~/mlm3/app_twin_source.sh status   # which code the app's twin uses
#   ~/mlm3/app_twin_source.sh clone    # app -> ~/mlm3/EDMORE/vendor/{talos-twin,emtwin}   (quit the app first)
#   ~/mlm3/app_twin_source.sh bundled  # back to the app's original code                     (quit the app first)
#
# How: the app runs its twin from <runtime>/twin and <runtime>/emtwin. "clone" renames those two folders to
# twin.bundled / emtwin.bundled (the untouched baseline) and puts symlinks to the clone in their place; "bundled"
# undoes it. The app's Python (its venv), MCP server, ports (AutoScript 7524) and window stay as they are.
# The baseline also stays inside the app itself (Contents/Resources/payload), so nothing is lost.
#
# An app update creates a new runtime folder with the bundled code: run "clone" again after updating.
# Tested 2026-12-15: app 0.4.1 runtime + EDMORE main 82263a1 (v0.4.2) -> twin starts, challenge 3.11 test runs.

set -e
BASE="$HOME/Library/Application Support/Microscopy Hackathon 3/runtime"
RT="$(ls -dt "$BASE"/*/ 2>/dev/null | while read -r d; do [ -e "$d/twin" ] && echo "${d%/}" && break; done)"
CLONE="$HOME/mlm3/EDMORE/vendor"
[ -n "$RT" ] || { echo "no app runtime under $BASE"; exit 1; }

app_running() { pgrep -f "Microscopy Hackathon 3.app/Contents/MacOS" >/dev/null || lsof -nP -iTCP:7524 -sTCP:LISTEN >/dev/null 2>&1; }

show() {
  for part in twin emtwin; do
    if [ -L "$RT/$part" ]; then echo "$part -> $(readlink "$RT/$part")   (clone)"
    else echo "$part: bundled code"; fi
  done
  echo "runtime: $RT"
}

case "${1:-status}" in
  status) show ;;
  clone)
    app_running && { echo "Quit the app first (menu bar icon -> Quit Completely), then run this again."; exit 1; }
    for pair in "twin:talos-twin" "emtwin:emtwin"; do
      part=${pair%%:*}; src=${pair#*:}
      [ -d "$CLONE/$src" ] || { echo "missing $CLONE/$src"; exit 1; }
      if [ ! -L "$RT/$part" ]; then mv "$RT/$part" "$RT/$part.bundled"; fi
      ln -sfn "$CLONE/$src" "$RT/$part"
    done
    show ;;
  bundled)
    app_running && { echo "Quit the app first (menu bar icon -> Quit Completely), then run this again."; exit 1; }
    for part in twin emtwin; do
      if [ -L "$RT/$part" ] && [ -d "$RT/$part.bundled" ]; then rm "$RT/$part" && mv "$RT/$part.bundled" "$RT/$part"; fi
    done
    show ;;
  *) echo "usage: $0 status|clone|bundled"; exit 1 ;;
esac
