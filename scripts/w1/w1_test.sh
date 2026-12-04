#!/usr/bin/env bash
# W1 study at CC-IN2P3: g, r, i, z, W1 calibrations and scans at known clusters on two test blocks.
#
#   source $REMA/scripts/slurm/ccin2p3.env            # and activate the Python environment
#   $REMA/scripts/w1/w1_test.sh STAGE
#
# Stages (each submits jobs and returns; run the next once the previous jobs are done):
#   prepare  galaxy tables of the blocks (two galaxy sets: psf, the configuration
#            scripts/w1/w1_dr11.yaml; nopsf, the same with survey.reject_psf false), the randoms
#            index, and the positions (scripts/w1/w1_positions.py)
#   calib    the footprint of the calibration block and one calibration per variant
#   scan     rema scan-positions of every variant at every positions table
#   status   what is there
#
# Variants: "NAME GALSET [--set ...]" lines; the defaults below, plus the lines of
# $OUTDIR/variants.extra when present.
#
# Environment (defaults in brackets): W1_OUTDIR [/sps/lsst/users/$USER/rema_w1], BLOCKS
# ["0 45 -10 5;0 60 -65 -40"], CALIB_BOX ["0 45 -10 5"], CHUNK [10], DRY_RUN=1 (print the sbatch
# commands only); settings of scripts/slurm/ccin2p3.env (DR11, NRAND, partitions, EXTRA_SBATCH).
set -euo pipefail

STAGE=${1:?stage: prepare, calib, scan or status}
REMA=${REMA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
OUTDIR=${W1_OUTDIR:-/sps/lsst/users/$USER/rema_w1}   # not OUTDIR: ccin2p3.env sets it
BLOCKS=${BLOCKS:-0 45 -10 5;0 60 -65 -40}
CALIB_BOX=${CALIB_BOX:-0 45 -10 5}
CHUNK=${CHUNK:-10}
NRAND=${NRAND:-4}
CONFIG=$REMA/scripts/w1/w1_dr11.yaml
POSITIONS=$OUTDIR/positions
LOGS=$OUTDIR/logs
TASK=$REMA/scripts/slurm/rema_task.sh
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-$OUTDIR/jax_cache}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$LOGS" "$POSITIONS"

VARIANTS="w1_z09 psf --set model.zrange=[0.05,0.9] --set scan.zrange=[0.05,1.0]
w1_z14 psf
w1_z14_nopsf nopsf --set survey.reject_psf=false"
[[ -s $OUTDIR/variants.extra ]] && VARIANTS+=$'\n'$(cat "$OUTDIR/variants.extra")

boxopts() {   # "RA0 RA1 DEC0 DEC1;..." -> --box RA0 RA1 DEC0 DEC1 ... (rema options)
    local b parts=()
    IFS=';' read -ra parts <<< "$1"
    for b in "${parts[@]}"; do printf -- '--box %s ' "$b"; done
}

submit() {    # submit NAME [sbatch options...] -- COMMAND...; prints the job id
    local name=$1; shift
    local opts=()
    while [[ $1 != -- ]]; do opts+=("$1"); shift; done
    shift
    local cmd=(sbatch --parsable --job-name "$name" ${EXTRA_SBATCH:-} "${opts[@]}" --wrap "$(printf '%q ' "$@")")
    if [[ ${DRY_RUN:-0} == 1 ]]; then echo "${cmd[*]}" >&2; echo 0; else "${cmd[@]}"; fi
}

galset_config() {   # GALSET -> configuration file
    if [[ $1 == nopsf ]]; then
        local f=$OUTDIR/w1_dr11_nopsf.yaml
        [[ -s $f ]] || python -c 'import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["survey"]["reject_psf"] = False
open(sys.argv[2], "w").write(yaml.safe_dump(c, sort_keys=False))' "$CONFIG" "$f"
        echo "$f"
    else
        echo "$CONFIG"
    fi
}

case $STAGE in
  prepare)
    for set in psf nopsf; do
        d=$OUTDIR/$set
        mkdir -p "$d"
        cfg=$(galset_config $set)
        [[ $set == nopsf && ! -e $d/randoms_index ]] && ln -s ../psf/randoms_index "$d/randoms_index"
        todo=$(rema todo --sweeps "$DR11/sweep/11.0" --galaxies "$d/galaxies" --index "$OUTDIR/psf/randoms_index" \
                   --chunk "$CHUNK" --nrand "$NRAND" $(boxopts "$BLOCKS"))
        garr=$(sed -n 's/^ingest_array=//p' <<< "$todo")
        if [[ -n $garr ]]; then
            j=$(submit w1-ingest-$set --partition "$PART_CPU" --array "$garr%30" --cpus-per-task 2 --mem 16G \
                    --time 6:00:00 --output "$LOGS/ingest_${set}_%a.log" -- \
                    env OUTDIR="$d" CONFIG="$cfg" CHUNK="$CHUNK" AREA_BOX="$BLOCKS" DR11="$DR11" "$TASK" ingest)
            echo "ingest $set: job $j, chunks $garr"
        fi
        if [[ $set == psf ]]; then
            rarr=$(sed -n 's/^randoms_array=//p' <<< "$todo")
            if [[ -n $rarr ]]; then
                j=$(submit w1-randoms --partition "$PART_CPU" --array "$rarr" --cpus-per-task 2 --mem 32G \
                        --time 4:00:00 --output "$LOGS/randoms_%a.log" -- \
                        env OUTDIR="$d" CONFIG="$cfg" AREA_BOX="$BLOCKS" DR11="$DR11" "$TASK" randoms)
                echo "randoms index: job $j, files $rarr"
            fi
        fi
    done
    IFS=';' read -ra blocks <<< "$BLOCKS"
    pb=(); for b in "${blocks[@]}"; do pb+=(--box "$b"); done
    [[ -s $POSITIONS/random.fits ]] || python "$REMA/scripts/w1/w1_positions.py" "$POSITIONS" \
        --inputs "$DR11/rema/rema_dr11_v0.2.0_scan_public/inputs" "${pb[@]}" ;;
  calib)
    fp=$OUTDIR/psf/footprint_calib.fits
    fpjob=()
    if [[ ! -s $fp ]]; then
        j=$(submit w1-maps --partition "$PART_CPU" --cpus-per-task 4 --mem 48G --time 4:00:00 \
                --output "$LOGS/maps.log" -- rema maps --index "$OUTDIR/psf/randoms_index" --nrand "$NRAND" \
                $(boxopts "$CALIB_BOX") --out "$fp" --config "$CONFIG")
        fpjob=(--dependency "afterok:$j"); echo "footprint: job $j"
    fi
    while read -r name set sets; do
        [[ -n $name ]] || continue
        out=$OUTDIR/calib/$name
        [[ -s $out/calib.fits ]] && { echo "$name: done"; continue; }
        mkdir -p "$out"
        # shellcheck disable=SC2086
        j=$(submit w1-calib-$name --partition "$PART_CPU" "${fpjob[@]}" --cpus-per-task 16 --mem 128G \
                --time 24:00:00 --output "$LOGS/calib_$name.log" -- \
                env JAX_PLATFORMS=cpu rema calibrate --galaxies "$OUTDIR/$set/galaxies" $(boxopts "$CALIB_BOX") \
                --footprint "$fp" --config "$(galset_config "$set")" $sets \
                --out "$out/calib.fits" --plots "$out/plots")
        echo "$name: job $j"
    done <<< "$VARIANTS" ;;
  scan)
    while read -r name set sets; do
        [[ -n $name ]] || continue
        cal=$OUTDIR/calib/$name/calib.fits
        [[ -s $cal ]] || { echo "$name: no calibration yet"; continue; }
        for p in "$POSITIONS"/*.fits; do
            cat=$(basename "$p" .fits)
            out=$OUTDIR/scan/$name/$cat.fits
            [[ -s $out ]] && continue
            mkdir -p "$(dirname "$out")"
            j=$(submit w1-scan-$name-$cat --partition "$PART_GPU" --gpus "$GPUS" --cpus-per-task "$REGION_CPUS" \
                    --mem 45G --time 12:00:00 --output "$LOGS/scan_${name}_$cat.log" -- \
                    env JAX_PLATFORMS=cuda rema scan-positions "$p" --out "$out" --calib "$cal" \
                    --galaxies "$OUTDIR/$set/galaxies" --index "$OUTDIR/psf/randoms_index" --nrand "$NRAND" \
                    --work "$OUTDIR/scan_work")
            echo "$name $cat: job $j"
        done
    done <<< "$VARIANTS" ;;
  status)
    for set in psf nopsf; do echo "$set: $(ls "$OUTDIR/$set/galaxies" 2>/dev/null | wc -l) galaxy tables"; done
    echo "randoms index: $(ls "$OUTDIR/psf/randoms_index"/*.json 2>/dev/null | wc -l) files"
    ls "$OUTDIR"/calib/*/calib.fits 2>/dev/null || true
    ls "$OUTDIR"/scan/*/*.fits 2>/dev/null || true
    du -sh "$OUTDIR" 2>/dev/null; squeue -u "$USER" -h -o "%i %j %T" | grep w1- || true ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
