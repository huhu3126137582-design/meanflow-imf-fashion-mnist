#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${FLOW_MAPS_PYTHON:-python}"
CLASSIFIER_CKPT="$ROOT_DIR/logs/fashion_mnist_fid/classifier.pt"
CKPTS=()
CONFIG="$ROOT_DIR/configs/fashion_mnist.py"
NUM_SAMPLES=10000
REBUILD_REAL_STATS=0
FORCE_TRAIN_CLASSIFIER=0

usage() {
    printf '%s\n' \
        "Usage: $0 [options]" \
        "" \
        "Options:" \
        "  --ckpt PATH                 MF/iMF checkpoint; may be repeated" \
        "  --config PATH               Training config" \
        "  --classifier-ckpt PATH      FashionMNIST classifier checkpoint" \
        "  --num-samples N             Generated samples (default: 10000)" \
        "  --rebuild-real-stats        Explicitly rebuild test10k real stats" \
        "  --force-train-classifier    Retrain and replace classifier" \
        "  -h, --help                  Show this help"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt)
            CKPTS+=("$2")
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --classifier-ckpt)
            CLASSIFIER_CKPT="$2"
            shift 2
            ;;
        --num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --rebuild-real-stats)
            REBUILD_REAL_STATS=1
            shift
            ;;
        --force-train-classifier)
            FORCE_TRAIN_CLASSIFIER=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${#CKPTS[@]}" -eq 0 ]]; then
    printf 'At least one --ckpt PATH is required.\n' >&2
    usage >&2
    exit 2
fi

if ! command -v "$PYTHON" >/dev/null 2>&1 && [[ ! -x "$PYTHON" ]]; then
    printf 'Python environment not found: %s\n' "$PYTHON" >&2
    exit 1
fi
for CKPT in "${CKPTS[@]}"; do
    if [[ ! -f "$CKPT" ]]; then
        printf 'Generation checkpoint not found: %s\n' "$CKPT" >&2
        exit 1
    fi
done
if [[ ! -f "$CONFIG" ]]; then
    printf 'Config not found: %s\n' "$CONFIG" >&2
    exit 1
fi

cd "$ROOT_DIR"
export PYTHONUNBUFFERED=1

if [[ ! -f "$CLASSIFIER_CKPT" || "$FORCE_TRAIN_CLASSIFIER" -eq 1 ]]; then
    TRAIN_ARGS=(
        "$PYTHON" train_fid_classifier.py
        --data_root data
        --output "$CLASSIFIER_CKPT"
    )
    if [[ -f "$CLASSIFIER_CKPT" ]]; then
        TRAIN_ARGS+=(--overwrite)
    fi
    "${TRAIN_ARGS[@]}"
else
    printf '>>> Reusing classifier checkpoint: %s\n' "$CLASSIFIER_CKPT"
fi

for INDEX in "${!CKPTS[@]}"; do
    CKPT="${CKPTS[$INDEX]}"
    EVAL_ARGS=(
        "$PYTHON" evaluate.py
        --ckpt "$CKPT"
        --config "$CONFIG"
        --fid_classifier_ckpt "$CLASSIFIER_CKPT"
        --sample_steps 1 2 4
        --num_samples "$NUM_SAMPLES"
    )
    if [[ "$REBUILD_REAL_STATS" -eq 1 && "$INDEX" -eq 0 ]]; then
        EVAL_ARGS+=(--rebuild_real_stats)
    fi
    "${EVAL_ARGS[@]}"
done
