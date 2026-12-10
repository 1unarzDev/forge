#!/bin/sh
# Build paper/main.pdf with tectonic (IEEEtran is fetched on first run). Usage: sh paper/build.sh [final]
# "final" hides every red draft marker (\draftfalse) for a check of the clean layout; do not ship with open TODOs.
cd "$(dirname "$0")" || exit 1
export TMPDIR="${TMPDIR:-$(cd .. && pwd)/.tmp}"
mkdir -p "$TMPDIR"
if [ "$1" = final ]; then
  sed 's/\\drafttrue/\\draftfalse/' main.tex > main_final.tex
  ~/.local/bin/tectonic main_final.tex 2>&1 | grep -v Fontconfig | grep -i -E "overfull|error|undefined|^!" | sort -u
  pdfinfo main_final.pdf | grep Pages
else
  ~/.local/bin/tectonic main.tex 2>&1 | grep -v Fontconfig | grep -i -E "overfull|error|undefined|^!" | sort -u
  pdfinfo main.pdf | grep Pages
fi
