#!/bin/sh
set -eu
case "$0" in */*) cd "${0%/*}" ;; esac
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
exec "${PY:-python}" -B -u -m omfm "$@"
