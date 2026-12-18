#!/usr/bin/env bash
# The BONES-SEED workflow of this fork for one robot, from the stem lists to the training list.
#
#     tools/bones_seed_pipeline.sh ROBOT NAME [main|floor|both]
#
# ROBOT is a roto robot name (unitree_g1) or an asset directory (assets/t800pro); NAME names the run: everything is
# written under runs/NAME/. Run it from the checkout, in tmux: the main list takes about half a day on 120 cores.
# It can be started again after a stop: roto skips the clips it has solved, and the other steps take minutes.
#
# Environment (defaults in brackets):
#     BONES_SEED  the BONES-SEED download with soma_uniform/bvh and metadata [~/bones_seed]
#     WORKERS     processes [the cores less 8]
#     RULES       the rules of select_stems.py [assets/t800pro/bones_seed]
#     SOMA_RIG    the SOMA rig [that of `roto prepare`]
#     POSE_LIMITS the rules of pose_check.py [pose_limits.txt of the robot's asset directory; no file, no check]
#
# Steps, for the main list (the floor list skips 7 and keeps every solved clip that passes 7b):
#     1  select_stems.py     the lists of main, floor and excluded clips, from the names and the metadata
#     2  roto run            every clip of the list
#     3  resolve_stopped.py  the clips that used the iteration budget, with 300 iterations
#     4  summarize_run.py    the status, the QA flags, the joints at their limits
#     5  ground_clips.py     the clips again, lowered onto the ground where they hover
#     6  contact_check.py    bodies that stand in the air, knees and hands on the ground
#     7  support_check.py    poses the feet cannot carry (the zero-moment point)
#     7b pose_check.py       hips turned into angles no motion asks for (needs the robot's pose_limits.txt)
#     8  train_stems.py      the training list: solved to the end, no knee down, no pose held off the feet, no such hip
#     9  side_balance.py     left against right over clips and their mirrored copies
#
# Output under runs/NAME/: stems_{main,floor,excluded}.txt; out_SET/ (roto) and out_SET_grounded/ (the clips to train
# on); stems_SET_train.txt (the clips of out_SET_grounded/ to use); reports/SET_*.txt and .csv.
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
ROBOT=$1
NAME=$2
SETS=${3:-main}
[ "$SETS" = both ] && SETS="main floor"

BONES_SEED=${BONES_SEED:-$HOME/bones_seed}
BVH=$BONES_SEED/soma_uniform/bvh
WORKERS=${WORKERS:-$(( $(nproc) > 16 ? $(nproc) - 8 : $(nproc) ))}
RULES=${RULES:-assets/t800pro/bones_seed}
RIG=()
[ -n "${SOMA_RIG:-}" ] && RIG=(--soma-rig "$SOMA_RIG")
if [ -z "${POSE_LIMITS:-}" ]; then
    if [ -d "$ROBOT" ]; then POSE_LIMITS=$ROBOT/pose_limits.txt; else POSE_LIMITS=assets/$ROBOT/pose_limits.txt; fi
fi
RUN=runs/$NAME
REP=$RUN/reports
mkdir -p "$REP"
unset PYTHONPATH    # a sourced ROS puts its Python packages on it

[ -d "$BVH" ] || { echo "no $BVH: set BONES_SEED"; exit 1; }
say() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

say "1 the stem lists"
if [ ! -s "$RUN/all_stems.txt" ]; then
    (cd "$BVH" && for f in */*.bvh; do k=${f#*/}; echo "${f%%/*}__${k%.bvh}"; done) > "$RUN/all_stems.txt"
fi
META=$(ls "$BONES_SEED"/metadata/*.csv 2>/dev/null | sort | tail -1 || true)
if [ -n "$META" ]; then
    uv run python tools/select_stems.py "$RUN/all_stems.txt" --metadata "$META" --rules "$RULES" --out-dir "$RUN" \
        > "$REP/select.txt"
else
    echo "no metadata csv under $BONES_SEED/metadata: the props: and position: rules are skipped"
    uv run python tools/select_stems.py "$RUN/all_stems.txt" --rules "$RULES" --out-dir "$RUN" > "$REP/select.txt"
fi
grep '^stems_' "$REP/select.txt"

for SET in $SETS; do
    STEMS=$RUN/stems_$SET.txt
    OUT=$RUN/out_$SET
    GROUNDED=${OUT}_grounded
    if [ ! -s "$STEMS" ]; then
        say "no clip in $STEMS: nothing to do for $SET"
        continue
    fi

    say "2 roto run, $SET: $(wc -l < "$STEMS") clips, $WORKERS workers"
    uv run roto run --stems "$STEMS" --bvh-root "$BVH" --out "$OUT" --workers "$WORKERS" --robot "$ROBOT" ${RIG[@]+"${RIG[@]}"}

    say "3 the clips that stopped at the iteration budget"
    uv run python tools/resolve_stopped.py "$OUT" --bvh-root "$BVH" --workers "$WORKERS" --robot "$ROBOT" ${RIG[@]+"${RIG[@]}"}

    say "4 the summary"
    uv run python tools/summarize_run.py "$OUT" --robot "$ROBOT" --bvh-root "$BVH" --csv "$OUT/summary.csv" \
        --workers "$WORKERS" ${RIG[@]+"${RIG[@]}"} > "$REP/${SET}_summary.txt"
    head -5 "$REP/${SET}_summary.txt"
    uv run python tools/group_run.py "$OUT" > "$REP/${SET}_groups.txt"
    uv run python tools/train_stems.py "$STEMS" "$OUT" > "$REP/${SET}_solved.txt"

    say "5 onto the ground"
    uv run python tools/ground_clips.py "$OUT" "$GROUNDED" "$REP/${SET}_solved.txt" --robot "$ROBOT" \
        --workers "$WORKERS" > "$REP/${SET}_ground.txt"
    cat "$REP/${SET}_ground.txt"

    say "6 the contact check on the lowered clips"
    uv run python tools/contact_check.py "$GROUNDED" "$REP/${SET}_solved.txt" --robot "$ROBOT" \
        --csv "$REP/${SET}_contact.csv" --workers "$WORKERS" > "$REP/${SET}_contact.txt"
    sed -n '2,12p' "$REP/${SET}_contact.txt"

    POSE=()
    if [ -f "$POSE_LIMITS" ]; then
        say "7b the pose check, rules of $POSE_LIMITS"
        uv run python tools/pose_check.py "$GROUNDED" "$REP/${SET}_solved.txt" "$POSE_LIMITS" \
            --csv "$REP/${SET}_pose.csv" --workers "$WORKERS" > "$REP/${SET}_pose.txt"
        grep 'clips to drop' "$REP/${SET}_pose.txt"
        POSE=(--pose "$REP/${SET}_pose.csv")
    else
        echo "no $POSE_LIMITS: the pose check is skipped"
    fi

    if [ "$SET" = main ]; then
        say "7 the support check on the lowered clips"
        uv run python tools/support_check.py "$GROUNDED" "$REP/${SET}_solved.txt" --robot "$ROBOT" \
            --csv "$REP/${SET}_support.csv" --workers "$WORKERS" > "$REP/${SET}_support.txt"
        sed -n '1,4p' "$REP/${SET}_support.txt"
        say "8 the training list"
        uv run python tools/train_stems.py "$STEMS" "$OUT" --contact "$REP/${SET}_contact.csv" \
            --support "$REP/${SET}_support.csv" ${POSE[@]+"${POSE[@]}"} > "$RUN/stems_${SET}_train.txt"
    else
        say "8 the training list (a floor list keeps every solved clip that passes the pose check)"
        uv run python tools/train_stems.py "$STEMS" "$OUT" ${POSE[@]+"${POSE[@]}"} > "$RUN/stems_${SET}_train.txt"
    fi

    say "9 left against right"
    uv run python tools/side_balance.py "$GROUNDED" "$RUN/stems_${SET}_train.txt" --workers "$WORKERS" \
        > "$REP/${SET}_side.txt" || echo "no pairs of a clip and its mirrored copy"

    say "done, $SET: $(wc -l < "$RUN/stems_${SET}_train.txt") clips to train on in $GROUNDED; reports in $REP"
done
