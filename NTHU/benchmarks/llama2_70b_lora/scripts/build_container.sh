#!/bin/bash
# Build containers/llama2_70b_lora_ngc25.04.def into a .sif, without root.
#
#   scripts/build_container.sh            # submits a Slurm job on a compute node
#
# Runs on a compute node rather than the login node: the build unpacks a ~20GB
# NGC image and compiles, and the compute nodes have 72 cores and a 238G tmpfs
# /tmp to do it in. The cache (downloaded layers) and the finished .sif go under
# $BUILD_DIR on NFS so they survive the job.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
[ -f "$ROOT/configs/site.env" ] && . "$ROOT/configs/site.env"
BUILD_DIR="${BUILD_DIR:-${WORK_ROOT:?set WORK_ROOT in configs/site.env}/build}"

DEF="$ROOT/containers/llama2_70b_lora_ngc25.04.def"
OUT="${SIF:-$BUILD_DIR/containers/llama2_70b_lora_ngc25.04.sif}"
mkdir -p "$(dirname "$OUT")" "$BUILD_DIR/apptainer-cache"

sbatch --job-name=build-sif --partition="$PARTITION" --nodes=1 --ntasks=1 \
  --cpus-per-task=72 --time=04:00:00 ${EXCLUDE_NODES:+--exclude=$EXCLUDE_NODES} \
  --output="$(dirname "$OUT")/build-%j.log" --wrap "
set -euo pipefail
export APPTAINER_CACHEDIR='$BUILD_DIR/apptainer-cache'
export APPTAINER_TMPDIR=\$(mktemp -d /tmp/apptainer-build.XXXX)
trap 'rm -rf \$APPTAINER_TMPDIR' EXIT
cd /tmp
apptainer build --fakeroot --force '$OUT' '$DEF'
apptainer exec '$OUT' cat /STACK_VERSIONS.txt /NEMO_COMMIT_HASH.env /MCORE_COMMIT_HASH.env
"
echo "building $OUT"
