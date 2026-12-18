#!/usr/bin/env bash
# Build SBML2LaTeX (Dräger et al. 2009; https://github.com/draeger-lab/SBML2LaTeX) into the user's cache, for the
# app's Explorer, which typesets a run's formulas from its report (phoskintime/networkmodel/app/latex.py).
#
# SBML2LaTeX is GPL-3.0 and written in Java: it is an external program, not part of PhosKinTime and not distributed
# with it. This script downloads its source at a fixed commit, builds its jar with Ant and keeps only the jar:
#   $XDG_CACHE_HOME/phoskintime/sbml2latex/SBML2LaTeX-1.0-with-dependencies.jar   (default ~/.cache)
# Needs git, a JDK (8 or later) and Ant. The source asks for Java 6, which current compilers refuse; the build is
# set to Java 8 instead (nothing else is changed).
set -euo pipefail
COMMIT=a08bb334830cf6f63ee4a1e1e144df56c2b3d698
for tool in git java javac ant; do
  command -v "$tool" >/dev/null || { echo "install_sbml2latex: '$tool' is needed (a JDK and Apache Ant)" >&2; exit 1; }
done
dest="${XDG_CACHE_HOME:-$HOME/.cache}/phoskintime/sbml2latex"
mkdir -p "$dest"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git -C "$work" init -q src
git -C "$work/src" remote add origin https://github.com/draeger-lab/SBML2LaTeX.git
git -C "$work/src" fetch -q --depth 1 origin "$COMMIT"
git -C "$work/src" checkout -q FETCH_HEAD
sed -i.orig 's/source="1\.6"/source="8"/g; s/target="1\.6"/target="8"/g' "$work/src/build.xml"
(cd "$work/src" && ant -q bigjar)
cp "$work/src/build/SBML2LaTeX-1.0-with-dependencies.jar" "$dest/"
cp "$work/src/LICENSE" "$dest/SBML2LaTeX.LICENSE"
echo "SBML2LaTeX built: $dest/SBML2LaTeX-1.0-with-dependencies.jar (GPL-3.0; restart the app to use it)"
