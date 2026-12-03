#!/bin/bash
# Competition day, one script, one submission: the ten MLPerf runs all queued at once
# as a dependency chain, then this script exits.
#
#   scripts/run_competition.sh
#
#   NRUNS=<1..10>            how many MLPerf runs (default 10; fewer is a rehearsal, not a
#                            submission)
#   SEEDS='s1 ...'           the MLPerf seeds, distinct, at least NRUNS of them
#   OUT=<dir>                the tree everything lands in (default $WORK_ROOT/runs/competition)
#   POWER_CAP=<W>            Grace+Hopper module power cap for the MLPerf runs (default 580,
#                            the same default source-or-patches/run_final.sh uses)
#   FAN_SPEED=<pct>          chassis fan duty for the MLPerf runs (default 30, as in
#                            source-or-patches/run_final.sh)
#   CPU_GOV / CPU_MAXFREQ    CPU governor and cap for the MLPerf runs, set by lora-reset
#                            through scripts/cpu_gov.sh (default schedutil / 2.0GHz)
#   PRECOOL=<s>              seconds of fans at PRECOOL_FAN% at the start of every MLPerf
#                            job (default 100; 0 or empty to skip). Before the trainer, so
#                            off MLPerf's clock.
#   FORCE=1                  submit even though another user has jobs queued or running
#
# Nothing has to stay alive on the login node: the jobs are chained with
# --dependency=afterany, so each starts when the one before it ends, however it
# ended, and a run that dies costs that run rather than the rest of the day.
#
#   lora-reset    1 node               fans $FAN_SPEED% / cap $POWER_CAP / CPU $CPU_GOV @ $CPU_MAXFREQ
#   nv-lora xN   14 nodes              $PRECOOL s pre-cool, then one MLPerf run, seeds in $SEEDS
#   lora-cpu-restore 1 node            CPU back to performance / each core's own maximum
#   lora-collect  1 node               extracts result_1..N.txt, prints the score
#
# Every job writes its own Slurm log -- no two jobs share an output file, and no two
# MLPerf runs share a RUN_DIR, because the MLPerf log is opened O_APPEND and a second
# writer on NFS silently overwrites the first one's tail.
#
#   $OUT/reset-<jid>.out
#   $OUT/run_<n>/slurm-<jid>.out        plus restore-<jid>.out, gpumon-*.csv, hydra/
#   $OUT/results/result_<n>.txt         n = 1..NRUNS, the MLPerf log TTT is read from
#   $OUT/cpu-restore-<jid>.out          the CPU going back to its defaults
#   $OUT/collect-<jid>.out              the summary table
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$HERE")"
. "$ROOT/configs/site.env"

OUT="${OUT:-$WORK_ROOT/runs/competition}"
NRUNS="${NRUNS:-10}"
POWER_CAP="${POWER_CAP:-580}"          # same default as source-or-patches/run_final.sh
FAN_SPEED="${FAN_SPEED:-30}"           # same default as source-or-patches/run_final.sh
CPU_GOV="${CPU_GOV:-schedutil}"
CPU_MAXFREQ="${CPU_MAXFREQ:-2.0GHz}"
PRECOOL="${PRECOOL:-100}"              # seconds of fans-at-100% before each MLPerf run
PRECOOL_FAN="${PRECOOL_FAN:-100}"
SEEDS=(${SEEDS:-1234 2468 4680 5678 5791 3579 6802 7913 8024 9135})
say() { printf '\n==> %s\n' "$1"; }

# --- pre-flight ------------------------------------------------------------
say "pre-flight"
[ "$NRUNS" -ge 1 ] && [ "$NRUNS" -le 10 ] || { echo "NRUNS must be 1..10" >&2; exit 1; }
SEEDS=("${SEEDS[@]:0:$NRUNS}")
[ ${#SEEDS[@]} -eq "$NRUNS" ] || { echo "need at least $NRUNS seeds, got ${#SEEDS[@]}" >&2; exit 1; }
[ "$(printf '%s\n' "${SEEDS[@]}" | sort -u | wc -l)" -eq "$NRUNS" ] || { echo "seeds must be distinct" >&2; exit 1; }
for p in "$ROOT/source-or-patches/run_final.sh" "$ROOT/source-or-patches/extract_result.sh" "$HERE/cpu_gov.sh"; do
  [ -e "$p" ] || { echo "missing: $p" >&2; exit 1; }
done
command -v fan_speed >/dev/null && command -v nv_power >/dev/null \
  || { echo "fan_speed/nv_power not on PATH" >&2; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists; move it aside or set OUT=" >&2; exit 1; }
# All 14 nodes, every benchmark: anyone else's job collides with the chain, and the
# chain only reserves nodes one job at a time.
others=$(squeue -h -o '%u %i %T' | awk -v me="$(whoami)" '$1!=me')
if [ -n "$others" ]; then
  echo "other users on the cluster:"; echo "$others"
  [ "${FORCE:-}" = 1 ] || { echo "refusing to submit; FORCE=1 to override" >&2; exit 1; }
fi
# `scancel` does not free the GPUs here: training processes survive holding
# ~90 GB and the next job dies at its first allocation. Nothing in the chain can check
# this later, so check now.
bad=0
for n in $(sinfo -h -N -o %N | sort -u); do
  pids=$(timeout 15 ssh -o BatchMode=yes "$n" \
    'nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader' 2>/dev/null) || continue
  [ -n "$pids" ] && { printf '  %s: %s\n' "$n" "$(echo "$pids" | paste -sd'; ' -)"; bad=1; }
done
[ $bad = 0 ] || { echo "GPUs are not free; kill those pids first" >&2; exit 1; }
command -v sh_all >/dev/null || { echo "sh_all not on PATH, cpu_gov.sh needs it" >&2; exit 1; }
echo "  all GPUs free, no other users, $NRUNS distinct seeds"
echo "  MLPerf runs: cap ${POWER_CAP}W, CPU $CPU_GOV @ $CPU_MAXFREQ, fans ${FAN_SPEED}%${PRECOOL:+, ${PRECOOL}s pre-cool at ${PRECOOL_FAN}%}"
[ "$NRUNS" = 10 ] || echo "  NRUNS=$NRUNS: a rehearsal, not a submission (a submission needs ten runs)"
mkdir -p "$OUT/results"

# --- 1. put the machine into the state the MLPerf runs want ------------------
# launch.sh sets fans and cap per run but never touches the CPU, so the governor set
# here is what every run in the chain uses.
dep=""
jid=$(sbatch --parsable --job-name=lora-reset --partition="$PARTITION" \
        --nodes=1 --ntasks=1 --cpus-per-task=1 --time=00:10:00 \
        --output="$OUT/reset-%j.out" --wrap "
fan_speed $FAN_SPEED > /dev/null 2>&1 && echo 'fans ${FAN_SPEED}%' || echo 'fan_speed failed'
nv_power $POWER_CAP > /dev/null 2>&1 && echo 'cap ${POWER_CAP} W module' || echo 'nv_power failed'
$HERE/cpu_gov.sh $CPU_GOV $CPU_MAXFREQ || echo 'cpu_gov failed'
")
printf '%-12s %-8s %s\n' lora-reset "$jid" "$OUT/reset-$jid.out" | tee -a "$OUT/jobs.txt"
dep="afterany:$jid"

# --- 2. the ten MLPerf runs ------------------------------------------------
# run_final.sh holds the one definition of a timed run (14 nodes, GBS=14, eval every
# 392 samples, 580 W, fans 30%); SUBMIT_ONLY=1 makes it queue and return instead of
# waiting. Every run but the last restores to $FAN_SPEED% / $POWER_CAP rather than the
# site defaults, because each run's restore job and the next run both become runnable
# when the run ends -- restoring to 1000 W could land after the next run has set its
# $POWER_CAP cap. Only the last run puts the machine back to 50% / 1000 W, and the
# collector job puts the CPU governor back.
# EXTRA_OVR is inherited by run_final.sh, so e.g. EXTRA_OVR='export MAX_STEPS=20'
# turns the chain into a plumbing test that will not converge.
for i in "${!SEEDS[@]}"; do
  n=$((i + 1)); s=${SEEDS[$i]}
  d="$OUT/run_$n"; mkdir -p "$d"; echo "$s" > "$d/seed"
  if [ "$n" -lt "$NRUNS" ]; then rest=("FAN_RESTORE=$FAN_SPEED" "POWER_RESTORE=$POWER_CAP"); else rest=(); fi
  env "${rest[@]}" SUBMIT_ONLY=1 ${dep:+DEPENDENCY="$dep"} SEED="$s" RUN_DIR="$d" \
    POWER_CAP="$POWER_CAP" FAN_SPEED="$FAN_SPEED" PRECOOL="$PRECOOL" PRECOOL_FAN="$PRECOOL_FAN" \
    "$ROOT/source-or-patches/run_final.sh" > "$d/submit.log" 2>&1 \
    || { echo "submitting run $n (seed $s) failed, see $d/submit.log" >&2; exit 1; }
  jid=$(cat "$d/jobid")
  printf '%-12s %-8s %s\n' "run_$n(seed $s)" "$jid" "$d/slurm-$jid.out" | tee -a "$OUT/jobs.txt"
  dep="afterany:$jid"
done

# --- 3. CPU restore --------------------------------------------------------
# Its own job rather than a line in the collector, for the same reason launch.sh gives
# the fans and the power cap their own nv-lora-restore job: the machine should go back
# the moment the last run ends, not after the collector has finished ten compliance
# checks, and it should not depend on the reporting job surviving. Same dependency as
# the collector, so the two run concurrently.
jid=$(sbatch --parsable --job-name=lora-cpu-restore --partition="$PARTITION" \
        --nodes=1 --ntasks=1 --cpus-per-task=1 --time=00:10:00 \
        --dependency="$dep" --output="$OUT/cpu-restore-%j.out" \
        --wrap "$HERE/cpu_gov.sh performance max")
printf '%-12s %-8s %s\n' lora-cpu-restore "$jid" "$OUT/cpu-restore-$jid.out" | tee -a "$OUT/jobs.txt"

# --- 4. collector ----------------------------------------------------------
# Written out as a script rather than a --wrap one-liner so it can be re-run by hand
# (`bash $OUT/collect.sh`) if the job itself is the thing that failed.
{ printf '#!/bin/bash\nOUT=%q\nROOT=%q\nNRUNS=%q\n' "$OUT" "$ROOT" "$NRUNS"; cat <<'COLLECT'
# Extract each run's MLPerf log from its own Slurm output into results/result_<n>.txt,
# lint it, then print the table and the score (the mean of the middle 8 of 10).
set -uo pipefail
cd "$OUT"            # the compliance checker drops a compliance_checker.log in its cwd
mkdir -p "$OUT/results"
for n in $(seq 1 "$NRUNS"); do
  d="$OUT/run_$n"
  echo "================ run $n  seed $(cat "$d/seed" 2>/dev/null || echo '?') ================"
  "$ROOT/source-or-patches/extract_result.sh" "$d" "$OUT/results/result_$n.txt" || echo "run $n FAILED"
done
echo "================ summary ================"
python3 - "$OUT/results" "$NRUNS" <<'PY'
import glob, json, os, statistics, sys
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "result_*.txt")),
                key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0])):
    n = int(f.rsplit("_", 1)[1].split(".")[0])
    try:
        ev = [json.loads(l[l.index("{"):]) for l in open(f)]
    except Exception as e:
        rows.append((n, "unreadable", None, None, None)); continue
    g = lambda k: next((e for e in ev if e["key"] == k), None)
    t0, stop = g("run_start"), g("run_stop")
    seed = g("seed")
    evals = [(e["metadata"]["samples_count"], e["value"]) for e in ev if e["key"] == "eval_accuracy"]
    conv = next((s for s, v in evals if v <= 0.925), None)
    ttt = (stop["time_ms"] - t0["time_ms"]) / 60000 if stop and t0 else None
    rows.append((n, stop["metadata"]["status"] if stop else "no run_stop",
                 seed["value"] if seed else None, conv, ttt))
print("%-5s %-11s %-8s %-10s %s" % ("run", "status", "seed", "converged", "TTT (min)"))
for n, st, seed, conv, ttt in rows:
    print("%-5d %-11s %-8s %-10s %s" % (n, st, seed if seed is not None else "-",
          conv if conv is not None else "-", "%.2f" % ttt if ttt else "-"))
nruns = int(sys.argv[2])
good = sorted(t for _, st, _, c, t in rows if st == "success" and c and t)
print("\n%d/%d runs reached 0.925." % (len(good), nruns))
if nruns < 10:
    print("NRUNS=%d, so this is a rehearsal: no score (a submission is ten runs, scored as" % nruns)
    print("the mean of the middle 8). Mean of these: %s"
          % ("%.2f min" % statistics.mean(good) if good else "-"))
elif len(good) == 10:
    print("score (mean of middle 8, fastest and slowest discarded): %.2f min"
          % statistics.mean(good[1:-1]))
elif len(good) == 9:
    print("nine good runs: one failure may be discarded, so the score is the mean of")
    print("the middle 8 of those ten results: %.2f min" % statistics.mean(good[1:-1]))
else:
    print("fewer than nine good runs -- re-run the bad seeds with SEED=<s> source-or-patches/run_final.sh")
PY
echo
if [ "$NRUNS" = 10 ]; then
  echo "next:"
  echo "  python -m mlperf_logging.rcp_checker $OUT/results --rcp_usage training --rcp_version 6.0.0 --verbose"
  echo "  (results/ is already laid out as TEAM/results/student_system/llama2_70b_lora/)"
else
  # rcp_checker drops the fastest and slowest result before averaging
  # (rcp_checker.py: subm_epochs[1:len(subm_epochs)-1]), so with fewer than three
  # files it averages an empty list and reports nan. Nothing to run here.
  echo "NRUNS=$NRUNS: rcp_checker needs the ten-file submission (it drops the fastest and"
  echo "slowest first, so it reports nan on a short rehearsal). The per-run compliance"
  echo "checks above are the whole check for a rehearsal."
fi
COLLECT
} > "$OUT/collect.sh"
chmod +x "$OUT/collect.sh"
jid=$(sbatch --parsable --job-name=lora-collect --partition="$PARTITION" \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --time=00:30:00 \
        --dependency="$dep" --output="$OUT/collect-%j.out" "$OUT/collect.sh")
printf '%-12s %-8s %s\n' lora-collect "$jid" "$OUT/collect-$jid.out" | tee -a "$OUT/jobs.txt"

# --- done ------------------------------------------------------------------
say "submitted; nothing needs to stay running on the login node"
squeue -u "$(whoami)" -o '%.8i %.16j %.9T %.11M %.11l %.20E' || true
cat <<EOF

  tree:     $OUT            (job list in $OUT/jobs.txt)
  watch:    squeue -u $(whoami)
  summary:  tail -f $OUT/collect-$jid.out      (or: bash $OUT/collect.sh)
  abort:    scancel -u $(whoami)               then check for leftover GPU pids,
            and note that every queued job fires in turn unless they are all cancelled
EOF
