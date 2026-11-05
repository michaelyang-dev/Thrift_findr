#!/usr/bin/env bash
# Unattended GPU run: set up the environment, build Fashion-Gen, fine-tune CLIP with and without the
# category input, predict the samples, and zip the results to bring back.
#
#   bash scripts/run_desktop.sh          (Git Bash on Windows, or Linux; from anywhere in the repo)
#
# Safe to re-run: finished steps are skipped. Everything is logged to outputs/logs/desktop_run_*.log.
# Optional environment variables:
#   TORCH_INDEX_URL   where Windows gets CUDA PyTorch (default https://download.pytorch.org/whl/cu128)
#   SKIP_ABLATION=1   skip the image-only (--ignore-inputs) fine-tune
#   SKIP_INSTALL=1    skip pip installs (re-runs)
#   FINETUNE_ARGS     extra flags for both fine-tunes, e.g. "--batch-size 32"
#   SKIP_CUDA_CHECK=1 / SKIP_FINGERPRINT=1   testing only

set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${THRIFTFINDR_OUTPUTS:-outputs}
DATA=${THRIFTFINDR_DATA:-data}
EXPECTED_FINGERPRINT=273706cd6e9c  # manifest the laptop results were computed on
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT/logs"
LOG="$OUT/logs/desktop_run_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
START=$(date +%s)

step() { echo; echo "=== [$(date +%H:%M:%S)] $*"; }
die() { echo; echo "ERROR: $*"; echo "Log: $LOG"; exit 1; }

case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WINDOWS=1 ;; *) WINDOWS=0 ;; esac

find_python() {
    local c
    for c in "py -3" python3 python; do
        if $c -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
            echo "$c"
            return 0
        fi
    done
    return 1
}

# --- environment
step "Python environment"
if [ ! -d .venv ]; then
    BASE_PY=$(find_python) || die "Python 3.10+ not found; install it from python.org and re-run"
    echo "creating .venv with $BASE_PY"
    $BASE_PY -m venv .venv
fi
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python.exe; fi
has_cuda() { "$PY" -c 'import torch, sys; sys.exit(not torch.cuda.is_available())' >/dev/null 2>&1; }
if [ "${SKIP_INSTALL:-0}" != 1 ]; then
    "$PY" -m pip install -q --upgrade pip
    if [ "$WINDOWS" = 1 ] && ! has_cuda; then  # plain pip gives Windows a CPU-only PyTorch
        "$PY" -m pip install -q --upgrade --force-reinstall torch torchvision \
            --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
    fi
    "$PY" -m pip install -q -r requirements.txt
    "$PY" -m pip install -q -e .
fi

step "GPU check"
"$PY" -c 'import torch; print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")'
if [ "${SKIP_CUDA_CHECK:-0}" != 1 ] && ! has_cuda; then
    die "PyTorch can't see the GPU. Get the pip command for your CUDA version from pytorch.org/get-started/locally,
       then re-run with TORCH_INDEX_URL=<its --index-url> bash scripts/run_desktop.sh"
fi

# --- data
step "Fashion-Gen dataset (first run: ~16 GB download)"
if [ -f "$DATA/processed/fashiongen/manifest.csv" ]; then
    echo "already built"
else
    "$PY" scripts/build_fashiongen.py
fi
FP=$("$PY" -c "from thriftfindr.data import manifest
print(manifest.fingerprint(manifest.load('fashiongen'), ('brand', 'season', 'category', 'price')))" | tr -d '\r')
echo "manifest fingerprint: $FP (laptop: $EXPECTED_FINGERPRINT)"
if [ "$FP" != "$EXPECTED_FINGERPRINT" ] && [ "${SKIP_FINGERPRINT:-0}" != 1 ]; then
    die "this manifest differs from the laptop's, so results would not be comparable. Stopping before training."
fi

# --- fine-tuning
done_already() {  # $1: regex for the results file name
    local f
    for f in "$OUT"/results/fashiongen/finetune_*.json; do
        [[ $(basename "$f") =~ $1 ]] && return 0
    done
    return 1
}

finetune() {  # $1: label, then extra flags
    local label=$1
    shift
    local run_log="$OUT/logs/finetune_${label}_$STAMP.log"
    # shellcheck disable=SC2206  # FINETUNE_ARGS is meant to split into flags
    local args=(--dataset fashiongen --backbone clip_vitb16 --tag category "$@" ${FINETUNE_ARGS:-})
    step "Fine-tune: $label"
    if ! "$PY" scripts/finetune.py "${args[@]}" 2>&1 | tee "$run_log"; then
        grep -qi "out of memory" "$run_log" || die "fine-tune ($label) failed"
        step "Out of GPU memory at batch 64; retrying $label with --batch-size 32"
        "$PY" scripts/finetune.py "${args[@]}" --batch-size 32 2>&1 | tee -a "$run_log" \
            || die "fine-tune ($label) failed at batch 32 too"
    fi
}

if done_already '^finetune_clip_vitb16_strong(_batch_size32)?_category\.json$'; then
    step "Fine-tune: with_category already done, skipping"
else
    finetune with_category
fi
if [ "${SKIP_ABLATION:-0}" = 1 ]; then
    step "Fine-tune: image_only skipped (SKIP_ABLATION=1)"
elif done_already '^finetune_clip_vitb16_strong(_batch_size32)?_noinputs_category\.json$'; then
    step "Fine-tune: image_only already done, skipping"
else
    finetune image_only --ignore-inputs
fi

# --- samples
step "Sample predictions"
CKPT=$(ls -t "$OUT"/checkpoints/fashiongen/clip_vitb16_strong*_category.pt 2>/dev/null | grep -v noinputs | head -1 || true)
if [ -z "$CKPT" ]; then
    echo "WARNING: no with-category checkpoint found; skipping samples"
else
    [ -f samples/raw/inputs.csv ] || "$PY" -c "import pandas as pd
m = pd.read_csv('samples/raw/manifest.csv', dtype=str)
m.assign(file=m.path.str.split('/').str[1])[['file', 'category']].to_csv('samples/raw/inputs.csv', index=False)"
    "$PY" scripts/predict.py "$CKPT" samples/raw/fashiongen --inputs-csv samples/raw/inputs.csv --annotate \
        --out samples/predictions/finetuned || echo "WARNING: sample predictions failed (the results are unaffected)"
fi

# --- summary and bundle
step "Summary"
"$PY" - "$OUT" "$LOG" <<'EOF'
import glob, json, os, sys, zipfile

out, log = sys.argv[1], sys.argv[2]
results = sorted(glob.glob(os.path.join(out, "results", "fashiongen", "finetune_*category*.json")))
bundle = list(results)
for f in results:
    r, name = json.load(open(f)), os.path.basename(f)[:-len(".json")]
    t, minutes = r["test"], sum(h["seconds"] for h in r["history"]) / 60
    print(f"{name}: best epoch {r['best_epoch']}, {minutes:.0f} min training"
          f"\n  brand {100 * t['brand']['accuracy']:.1f}%  season {100 * t['season']['accuracy']:.1f}%"
          f"  MSRP median error {t['price']['mdape_pct']:.1f}%  within 25% {100 * t['price']['within_25pct']:.1f}%"
          f"\n  manifest {r.get('manifest_fingerprint', '?')}")
    bundle.append(os.path.join(os.path.dirname(f), "predictions", name + ".csv"))
bundle += glob.glob(os.path.join("samples", "predictions", "finetuned", "*")) + [log]
bundle += glob.glob(os.path.join(out, "logs", "finetune_*.log"))
zpath = os.path.join(out, "logs", "desktop_results.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in bundle:
        if os.path.isfile(p) and p != zpath:
            z.write(p, os.path.relpath(p))
print(f"\nBring back: {zpath}  ({len(bundle)} files; unzip in the laptop repo root)")
EOF
echo "Checkpoints (~600 MB each, only needed to run predictions on the laptop): $OUT/checkpoints/fashiongen/"
echo "Total time: $(( ($(date +%s) - START) / 60 )) min. Log: $LOG"
