#!/bin/sh
# Usage: expectAbort.sh <expected substring>... -- <command...>
# Passes only if the command exits non-zero and prints every substring.
substrings=
while [ "$1" != "--" ]; do
    substrings="$substrings
$1"
    shift
done
shift
out=$("$@" 2>&1)
status=$?
printf '%s\n' "$out"
if [ "$status" -eq 0 ]; then
    echo "FAIL: command exited 0, expected an abort"
    exit 1
fi
rc=0
IFS='
'
for s in $substrings; do
    [ -z "$s" ] && continue
    case "$out" in
    *"$s"*) ;;
    *)
        echo "FAIL: output lacks '$s'"
        rc=1
        ;;
    esac
done
exit $rc
