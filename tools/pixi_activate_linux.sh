#!/bin/sh
# Linux activation of the pixi environments (pixi.toml [target.linux-64.activation]).
# libcellml's PyPI wheel (0.7.2, the latest there is, used by sbml2cellml) links against libxml2.so.2 and finds
# libraries only in its own folder (RUNPATH $ORIGIN), while conda-forge's libxml2 (2.14 and later) ships a higher
# soname and no longer provides that name. A link in libcellml's package folder inside the environment (never the
# system) to the environment's own libxml2 lets it load; its parser and validator work against it (KNOWN_ISSUES V32).
#
# The soname is resolved rather than assumed: the shim used to name libxml2.so.16, so the next bump of that number
# would have left libcellml failing to import with nothing to say why. The newest libxml2.so.* in the environment is
# used, and a library whose name is already correct needs no link at all.
[ -n "$CONDA_PREFIX" ] || return 0 2>/dev/null || exit 0

# The newest libxml2.so.<n> the environment ships, by version sort so .so.9 does not beat .so.16. Only the soname
# form is taken (libxml2.so.16, not libxml2.so.16.1.4): the soname is the name that survives a patch release.
_xml2=""
for _c in $(ls -1 "$CONDA_PREFIX"/lib/libxml2.so.* 2>/dev/null | sort -V); do
  case "${_c##*/}" in
    libxml2.so.*.*) : ;;            # libxml2.so.16.1.4 and the like: a patch file, not the soname
    libxml2.so.[0-9]*) _xml2="$_c" ;;
  esac
done
[ -n "$_xml2" ] || return 0 2>/dev/null || exit 0

for _d in "$CONDA_PREFIX"/lib/python3*/site-packages/libcellml; do
  [ -d "$_d" ] || continue
  # a wheel that bundles or targets the environment's soname needs no shim; remove a stale link first
  if [ -L "$_d/libxml2.so.2" ] && [ ! -e "$_d/libxml2.so.2" ]; then
    rm -f "$_d/libxml2.so.2" 2>/dev/null || true
  fi
  if [ ! -e "$_d/libxml2.so.2" ]; then
    ln -s "$_xml2" "$_d/libxml2.so.2" 2>/dev/null || true
  fi
done
unset _xml2 _d _c
