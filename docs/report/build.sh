#!/bin/sh
# Build the final report. Two pdflatex passes, because the cross-references
# (\cref to the figures) are only right on the second.
#
#   ./build.sh                       final_project_writeup.tex
#   ./build.sh other.tex             any other .tex in this directory
#
# The PDF and all the aux files land in build/, which is not tracked.
#
# The class files live beside this script: ieeeconf.cls, a thin wrapper the
# IEEE Signal Processing Society maintains, and IEEEtran.cls, which it loads.
# TeX finds them because we run from this directory. Figures come from here
# and from ../figures/ by the \graphicspath in the document.

set -e

cd "$(dirname "$0")"

# MacTeX installs here and does not always put itself on PATH.
if [ -d /Library/TeX/texbin ]; then
	PATH="/Library/TeX/texbin:$PATH"
	export PATH
fi

if ! command -v pdflatex > /dev/null 2>&1; then
	echo "build.sh: no pdflatex on PATH." >&2
	echo "  macOS:  install MacTeX, or BasicTeX for a smaller one" >&2
	echo "  or just upload ieeeconf.cls and the figures to Overleaf" >&2
	exit 1
fi

TEX="${1:-final_project_writeup.tex}"
STEM="$(basename "$TEX" .tex)"
OUT=build

mkdir -p "$OUT"

for pass in 1 2; do
	echo "pass $pass/2: $TEX"
	# -halt-on-error so a broken document stops here rather than leaving a
	# stale PDF from the last good build sitting in build/ looking current.
	if ! pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
			-output-directory="$OUT" "$TEX" > "$OUT/$STEM.pass$pass.log" 2>&1; then
		echo >&2
		echo "build.sh: pdflatex failed on pass $pass. The error:" >&2
		grep -E '^(\./)?[^ ]+\.(tex|cls|sty):[0-9]+:|^! ' \
			"$OUT/$STEM.pass$pass.log" | head -20 >&2
		echo >&2
		echo "Full log: $PWD/$OUT/$STEM.pass$pass.log" >&2
		exit 1
	fi
done

LOG="$OUT/$STEM.pass2.log"

# Things that compile but are still wrong. A \cref whose label does not exist
# prints "??" in the PDF; pdflatex says so in the log and exits 0 anyway.
if grep -q "Reference .* undefined\|Citation .* undefined" "$LOG"; then
	echo
	echo "warning: undefined references, which print as ?? in the PDF:"
	grep -o "Reference \`[^']*'\|Citation \`[^']*'" "$LOG" | sort -u | sed 's/^/  /'
fi

if grep -q "Overfull \\\\hbox" "$LOG"; then
	echo
	echo "warning: overfull hboxes, text running into the margin:"
	grep "Overfull \\\\hbox" "$LOG" | head -5 | sed 's/^/  /'
fi

PAGES=$(tr -d '\n' < "$LOG" | grep -o "Output written on [^(]*([0-9]* pages" |
	grep -o "[0-9]* pages" || echo "? pages")

echo
echo "$OUT/$STEM.pdf ($PAGES)"
echo "The report is 4 pages minimum, 6 maximum."
