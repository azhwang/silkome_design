#!/usr/bin/env bash
# Build BENCHMARK.tex and BENCHMARK.pdf from BENCHMARK.md.
#
# Requires: pandoc and a LaTeX engine (pdflatex, e.g. from texlive-latex-recommended
# + texlive-latex-extra + texlive-fonts-recommended + lmodern). No network, no API key.
#
#   ./build_pdf.sh
#
# Produces BENCHMARK.tex (LaTeX source) and BENCHMARK.pdf (8 pp.). The figures in
# figures/ must already exist (regenerate them with: python3 make_figures.py).
set -euo pipefail
cd "$(dirname "$0")"

SRC=BENCHMARK.md
STEM=BENCHMARK
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Drop the leading H1 so the title is not printed twice (metadata title -> \maketitle).
awk 'NR==1 && /^# / {next} {print}' "$SRC" > "$TMP/body.md"

# Map the Unicode glyphs the write-up uses to LaTeX under pdflatex/inputenc.
cat > "$TMP/header.tex" <<'TEX'
\usepackage{amssymb}
\usepackage{textcomp}
\DeclareUnicodeCharacter{03C1}{\ensuremath{\rho}}
\DeclareUnicodeCharacter{03B2}{\ensuremath{\beta}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{2605}{\ensuremath{\bigstar}}
\DeclareUnicodeCharacter{2194}{\ensuremath{\leftrightarrow}}
\DeclareUnicodeCharacter{00B7}{\textperiodcentered}
\DeclareUnicodeCharacter{2011}{-}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{00A7}{\S}
TEX

TITLE="A shortcut-controlled benchmark for predicting spider dragline fiber mechanics from silkome sequence"

pandoc "$TMP/body.md" -o "$STEM.tex" --standalone --from gfm \
  -H "$TMP/header.tex" \
  --metadata title="$TITLE" \
  --metadata date="Draft, $(date +%Y-%m-%d)" \
  -V geometry:margin=1in -V colorlinks=true -V linkcolor=blue -V urlcolor=blue

# Two passes so the section cross-references / links resolve.
for _ in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error "$STEM.tex" > "$TMP/pdflatex.log" 2>&1 \
    || { echo "pdflatex failed; tail of log:"; tail -25 "$TMP/pdflatex.log"; exit 1; }
done
rm -f "$STEM.aux" "$STEM.log" "$STEM.out" "$STEM.toc"

echo "built $STEM.tex and $STEM.pdf ($(pdfinfo "$STEM.pdf" 2>/dev/null | awk '/Pages/{print $2}') pp.)"
