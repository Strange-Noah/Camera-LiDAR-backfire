#!/usr/bin/env bash
set -euo pipefail
root=$1
expected=$2
stop_at=$3
role=$4
[[ -n "${RUNPOD_POD_ID:-}" || ! -r /etc/environment ]] || source /etc/environment
test -n "${RUNPOD_POD_ID:-}" && test "$RUNPOD_POD_ID" = "$expected"
command -v runpodctl >/dev/null
umask 077
printf '{"status":"ARMED","role":"%s","stop_at":%s}\n' "$role" "$stop_at" > "$root/REMOTE_GUARD-$role.partial"
mv "$root/REMOTE_GUARD-$role.partial" "$root/REMOTE_GUARD-$role.json"
while (( $(date +%s)<stop_at )); do
  if [[ "$role" = quality ]]; then
    if [[ -e "$root/QUALITY_DONE.json" ]]; then sleep 35; break; fi
  else
    [[ ! -e "$root/END_PHASE_IV_PILOT" ]] || break
  fi
  sleep 3
done
if [[ "$role" = formal ]]; then
  touch "$root/BUDGET_STOP"
fi
printf '{"status":"REQUESTING_SELF_STOP","role":"%s","at":%s}\n' "$role" "$(date +%s)" > "$root/SELF_STOP-$role.partial"
mv "$root/SELF_STOP-$role.partial" "$root/SELF_STOP-$role.json"
for attempt in 1 2 3 4 5 6; do
  timeout -k 2 12 runpodctl stop pod "$expected" >/dev/null 2>&1 && exit 0
  timeout -k 2 12 runpodctl pod stop "$expected" >/dev/null 2>&1 && exit 0
  sleep 4
done
exit 1
