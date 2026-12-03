#!/usr/bin/env bash
# Set the CPU governor and maximum frequency on every node, as root.
#
#   scripts/cpu_gov.sh schedutil 2.0GHz     # what the MLPerf runs want
#   scripts/cpu_gov.sh performance max      # back to the cluster's default
#   HOSTS=node1,node2 scripts/cpu_gov.sh schedutil 2.0GHz
#
# A bare number is kHz, which is what cpupower assumes with no unit suffix;
# `2.0GHz` and `1500000` are both fine.
#
# `max` means every core at its OWN ceiling, and has to be done per core rather
# than by reading cpu0: on these Grace CPUs cpuinfo_max_freq differs between
# cores of one socket (measured 3.330-3.384 GHz on head, 3.402-3.420 GHz on
# work13). Pushing cpu0's value to all of them -- which is what this script
# did until it was checked -- clamps every core whose own ceiling is higher: 23 of work13's 72
# cores were left below their maximum by that bug. So for `max` the ceiling is
# copied from each core's cpuinfo_max_freq, and cpupower only sets the governor.
#
# There is no passwordless root here. Rather than carry the shared root password in
# this repo, this goes through the site's own `sh_all --root`, which already holds
# it -- the same path nv_power takes. sh_all walks the nodes sequentially and names
# the ones that failed.
#
# The governor and ceiling stay set until something puts them back:
# scripts/run_competition.sh's collector job runs `performance max` at the end of
# the chain, but a cancelled chain leaves them as they are, so put them back by
# hand after any scancel.
set -uo pipefail
GOV="${1:?usage: cpu_gov.sh <governor> <max-freq|max>}"
MAXF="${2:?usage: cpu_gov.sh <governor> <max-freq|max>}"
HOSTS="${HOSTS:-all}"
command -v sh_all >/dev/null || { echo "sh_all not on PATH" >&2; exit 1; }

if [ "$MAXF" = max ]; then
  remote='for c in /sys/devices/system/cpu/cpu*/cpufreq; do cat "$c/cpuinfo_max_freq" > "$c/scaling_max_freq"; done; cpupower frequency-set -g '"$GOV"' > /dev/null'
  what="governor $GOV, ceiling back to each core's own maximum"
else
  remote='cpupower frequency-set -g '"$GOV"' -u '"$MAXF"' > /dev/null'
  what="governor $GOV, ceiling $MAXF"
fi

sh_all --hosts="$HOSTS" --root "$remote" > /dev/null \
  || { echo "cpu_gov: $what FAILED on at least one node" >&2; exit 1; }
echo "cpu_gov: $what (hosts: $HOSTS)"
