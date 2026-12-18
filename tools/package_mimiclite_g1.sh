#!/usr/bin/env bash
# Package the G1 training data of MimicLite's mixture with roto's BONES-SEED clips in place of its `sonic` dataset.
#
#     tools/package_mimiclite_g1.sh [RUN [PKG]]
#
# RUN is the name of a run of tools/bones_seed_pipeline.sh on the G1 (default g1: runs/g1/); PKG the package
# directory (default ~/mimiclite_g1_roto). Run it from the checkout. Set the proxy for Hugging Face first, as for
# any `hf download`. It can be started again: finished downloads are not fetched twice.
#
# Environment: ROBOT, the asset directory the run was solved on [assets/g1_lower]; WORKERS [the cores less 8];
# TAR=1 to write PKG.tar beside PKG at the end.
#
# Steps:
#     1  the G1 model of MimicLite (elijahgalahad/g1_xmls), into PKG/g1_xmls
#     2  contact_check.py again when its table has no one-leg columns
#     3  to_any4hdmi.py: the clips of runs/RUN/stems_main_train.txt as PKG/datasets/roto_bones_seed, checked against
#        the joints and joint ranges of that model
#     4  the eight public G1 datasets of the mixture, from Hugging Face, into PKG/datasets/
#     5  mimiclite_mixture.py: the one-leg view, PKG/mixture_roto.yaml and PKG/PACKAGE.md
#
# A dataset that cannot be downloaded is reported and left out of mixture_roto.yaml; the script goes on.
set -euo pipefail
RUN=${1:-g1}
PKG=${2:-$HOME/mimiclite_g1_roto}
ROBOT=${ROBOT:-assets/g1_lower}
WORKERS=${WORKERS:-$(( $(nproc) > 16 ? $(nproc) - 8 : $(nproc) ))}
R=runs/$RUN
unset PYTHONPATH
for f in "$R/out_main_grounded" "$R/stems_main_train.txt" "$R/reports/main_solved.txt"; do
    [ -e "$f" ] || { echo "no $f: run tools/bones_seed_pipeline.sh $ROBOT $RUN first"; exit 1; }
done
HF=$(command -v hf || command -v huggingface-cli || true)
say() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }
[ -n "$HF" ] || echo "no hf command (pip install huggingface_hub): nothing will be downloaded"
fetch() {    # fetch REPO TYPE DIR: three tries
    local i
    [ -n "$HF" ] || return 1
    for i in 1 2 3; do
        "$HF" download "$1" --repo-type "$2" --local-dir "$3" > /dev/null && return 0
        echo "  try $i of $1 failed"
        sleep 5
    done
    return 1
}
mkdir -p "$PKG/datasets"

say "1 the G1 model of MimicLite"
XML=$PKG/g1_xmls/g1-mode_13_15.xml
if [ ! -f "$XML" ]; then
    fetch elijahgalahad/g1_xmls dataset "$PKG/g1_xmls" || fetch elijahgalahad/g1_xmls model "$PKG/g1_xmls" || true
fi
TARGET=()
if [ -f "$XML" ]; then
    TARGET=(--target-mjcf "$XML")
    echo "$XML"
else
    echo "not downloaded: the clips are written without the check against its joints and ranges"
fi

say "2 the one-leg columns of the contact table"
if ! head -1 "$R/reports/main_contact.csv" 2> /dev/null | grep -q single_frac; then
    uv run python tools/contact_check.py "$R/out_main_grounded" "$R/reports/main_solved.txt" --robot "$ROBOT" \
        --csv "$R/reports/main_contact.csv" --workers "$WORKERS" > "$R/reports/main_contact.txt"
fi
sed -n '1p' "$R/reports/main_contact.txt"

say "3 roto's BONES-SEED clips as an any4hdmi dataset"
uv run python tools/to_any4hdmi.py "$R/out_main_grounded" "$PKG/datasets/roto_bones_seed" "$R/stems_main_train.txt" \
    --name roto_bones_seed --robot "$ROBOT" --mjcf hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml \
    --workers "$WORKERS" ${TARGET[@]+"${TARGET[@]}"} | tee "$PKG/roto_bones_seed_conversion.txt"

say "4 the public G1 datasets of the mixture"
for D in lafan 100style ground-motions amass-hard extreme-motions extreme-demo high-dynamic-sequences real-pico; do
    if [ -f "$PKG/datasets/$D/manifest.json" ]; then
        echo "  $D: present"
    elif fetch "elijahgalahad/any4hdmi-g1-$D" dataset "$PKG/datasets/$D"; then
        echo "  $D: downloaded"
    else
        echo "  $D: NOT downloaded"
    fi
done

say "5 the view, the configuration and the summary"
uv run python tools/mimiclite_mixture.py "$PKG" --contact "$R/reports/main_contact.csv"
echo
du -sh "$PKG"/datasets/* 2> /dev/null | sed 's/^/  /'
du -sh "$PKG" | sed 's/^/  /'
if [ "${TAR:-0}" = 1 ]; then
    say "the archive"
    tar -cf "$PKG.tar" -C "$(dirname "$PKG")" "$(basename "$PKG")"
    ls -la "$PKG.tar"
fi
say "done: $PKG"
