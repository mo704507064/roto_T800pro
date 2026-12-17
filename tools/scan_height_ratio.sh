#!/usr/bin/env bash
# Try source scales of a robot on a sample of BONES-SEED clips, to choose the height ratio of its SOMA binding.
#
#     tools/scan_height_ratio.sh ASSET_DIR STEMS RATIO [RATIO ...]
#     tools/scan_height_ratio.sh ASSET_DIR STEMS lower
#
# ASSET_DIR is the asset directory of the robot (a copy, when the robot ships with roto: the scan writes its
# soma_targets.npz); STEMS a stem list, of which N original clips, evenly spaced, are solved at each RATIO: the
# robot height of the binding as a multiple of its height extent (tools/fit_robot_height.py --ratio). The fit to
# the legs and feet, `fit_robot_height.py ASSET_DIR RIG --parts lower --dry-run`, is where to centre the ratios; the
# word `lower` in place of the ratios takes that fit F and scans F - 0.02, F - 0.01, F and F + 0.01.
#
# Environment: BONES_SEED [~/bones_seed], WORKERS [the cores less 8], N [50], SOMA_RIG [that of `roto prepare`].
#
# It prints one row per ratio: the clips solved, the median over the clips of hover_mm_med (the standing foot above
# its source), the 95th percentile over the clips of ground_slip_cms_p95 (robot surface that moves along the
# ground), the median stance slip and the median foot lift ratio against the source. A larger ratio lifts the feet
# further in a step and leaves the standing foot higher. The binding keeps the last ratio: set the one you choose
# with fit_robot_height.py --ratio. The runs stay under scan/<the name of ASSET_DIR>/.
set -euo pipefail
if [ $# -lt 3 ]; then
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
ASSET=${1%/}
STEMS=$2
shift 2
BONES_SEED=${BONES_SEED:-$HOME/bones_seed}
BVH=$BONES_SEED/soma_uniform/bvh
WORKERS=${WORKERS:-$(( $(nproc) > 16 ? $(nproc) - 8 : $(nproc) ))}
N=${N:-50}
RIG_FILE=${SOMA_RIG:-$HOME/.cache/roto/soma_rig.npz}
unset PYTHONPATH
DIR=scan/$(basename "$ASSET")
mkdir -p "$DIR"
if [ "$1" = lower ]; then
    FIT=$(uv run python tools/fit_robot_height.py "$ASSET" "$RIG_FILE" --parts lower --dry-run \
        | sed -n 's/.*ratio \([0-9.]*\),.*/\1/p')
    echo "the fit to the legs and feet: ratio $FIT"
    set -- $(awk -v f="$FIT" 'BEGIN { printf "%.3f %.3f %.3f %.3f", f - 0.02, f - 0.01, f, f + 0.01 }')
fi
grep -v '_M$' "$STEMS" | awk -v n="$N" '{ a[NR] = $0 } END { step = NR > n ? int(NR / n) : 1; for (i = 1; i <= NR && c < n; i += step) { print a[i]; c++ } }' \
    > "$DIR/stems.txt"
echo "$(wc -l < "$DIR/stems.txt") clips of $STEMS"
for R in "$@"; do
    uv run python tools/fit_robot_height.py "$ASSET" "$RIG_FILE" --ratio "$R" > /dev/null
    uv run roto run --stems "$DIR/stems.txt" --bvh-root "$BVH" --out "$DIR/r$R" --workers "$WORKERS" \
        --robot "$ASSET" --soma-rig "$RIG_FILE" > "$DIR/r$R.log"
    uv run python tools/summarize_run.py "$DIR/r$R" --robot "$ASSET" --bvh-root "$BVH" --lift-sample 0 \
        --soma-rig "$RIG_FILE" --workers "$WORKERS" > "$DIR/r$R.txt" 2> /dev/null
done
printf '%-7s %-9s %-13s %-17s %-12s %s\n' ratio solved hover_mm ground_slip_p95 stance_slip lift_ratio
for R in "$@"; do
    T=$DIR/r$R.txt
    printf '%-7s %-9s %-13s %-17s %-12s %s\n' "$R" \
        "$(sed -n '1s/.*clips, \([0-9]*\) solved/\1/p' "$T")" \
        "$(sed -n 's/^  hover_mm_med *median \([^,]*\),.*/\1/p' "$T")" \
        "$(sed -n 's/^  ground_slip_cms_p95 *median [^,]*, p95 \([^,]*\),.*/\1/p' "$T")" \
        "$(sed -n 's/^  slip_cms *median \([^,]*\),.*/\1/p' "$T")" \
        "$(sed -n 's/^foot lift ratio.*: median \([^,]*\),.*/\1/p' "$T")"
done
echo "the binding of $ASSET now has the ratio ${*: -1}"
