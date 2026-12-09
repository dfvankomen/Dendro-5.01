#!/bin/sh
# Usage: expectTPRestoreAbort.sh <expected substring> <command...>
# Passes only if the command exits non-zero and prints the substring.
expected=$1
shift
out=$("$@" 2>&1)
status=$?
printf '%s\n' "$out"
if [ "$status" -eq 0 ]; then
    echo "FAIL: command exited 0, expected an abort"
    exit 1
fi
case "$out" in
*"$expected"*) exit 0 ;;
*)
    echo "FAIL: output lacks '$expected'"
    exit 1
    ;;
esac
