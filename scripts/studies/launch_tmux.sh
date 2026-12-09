#!/bin/bash

set -e

# Ensure we are in the project root directory
cd "$(dirname "$0")/../.."
PROJECT_ROOT="$PWD"

MODE="standard"
RESUME_FLAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --resume)
            RESUME_FLAG="--resume"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--mode standard|constant_area] [--resume]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--mode standard|constant_area] [--resume]"
            exit 1
            ;;
    esac
done

if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
    PYTHON_CMD="$PROJECT_ROOT/.venv/bin/python"
elif [ -x "$PROJECT_ROOT/venv/bin/python" ]; then
    PYTHON_CMD="$PROJECT_ROOT/venv/bin/python"
else
    PYTHON_CMD="$(command -v python3 || command -v python)"
fi

if [ "$MODE" = "constant_area" ]; then
    SESSION_NAME="cfd_constant_area_studies"
    EVALUATOR_FLAG="constant_area"
    PREFIX="constantArea_"
    configs=(
        "5 1 6   constantArea_eps5_m1_p6"
        "5 1 12  constantArea_eps5_m1_p12"
    )
elif [ "$MODE" = "standard" ]; then
    SESSION_NAME="cfd_studies"
    EVALUATOR_FLAG="variable_area"
    PREFIX=""
    configs=(
        "5 1 6   eps5_m1_p6"
        "5 1 12  eps5_m1_p12"
        "5 2 6   eps5_m2_p6"
        "5 2 12  eps5_m2_p12"
        "2 2 6   eps2_m2_p6"
        "2 2 12  eps2_m2_p12"
        "8 2 12  eps8_m2_p12"
    )
else
    echo "Error: Invalid --mode '$MODE'. Expected 'standard' or 'constant_area'."
    exit 1
fi

echo "=========================================================="
echo "Preparing to launch ${#configs[@]} CFD scale studies in tmux..."
echo "Mode:         $MODE"
echo "Project Root: $PROJECT_ROOT"
echo "Python:       $PYTHON_CMD"
echo "Session Name: $SESSION_NAME"
echo "=========================================================="

if [ -n "$TMUX" ]; then
    echo "Error: Already inside a tmux session. Exit it first to launch studies."
    exit 1
fi

tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true

read -r eps mult pts win_name <<< "${configs[0]}"
study_name="${PREFIX}epsilonParam${eps}_candidateMultiplayer${mult}_controlPointsNumber${pts}"
workspace_dir="tmp/${PREFIX}workspace_eps${eps}_mult${mult}_pts${pts}"

echo "  -> Spawning first window: $win_name ($study_name)"
tmux new-session -d -s "$SESSION_NAME" -n "$win_name" -c "$PROJECT_ROOT" \
    "bash -c '\"$PYTHON_CMD\" scripts/studies/run_scale_study.py --evaluator \"$EVALUATOR_FLAG\" --epsilon $eps --multiplier $mult --control-points $pts --workspace-dir \"$workspace_dir\" --study-name \"$study_name\" $RESUME_FLAG; exec bash'"

for ((i=1; i<${#configs[@]}; i++)); do
    read -r eps mult pts win_name <<< "${configs[$i]}"
    study_name="${PREFIX}epsilonParam${eps}_candidateMultiplayer${mult}_controlPointsNumber${pts}"
    workspace_dir="tmp/${PREFIX}workspace_eps${eps}_mult${mult}_pts${pts}"

    echo "  -> Spawning window $i: $win_name ($study_name)"
    tmux new-window -t "$SESSION_NAME" -n "$win_name" -c "$PROJECT_ROOT" \
        "bash -c '\"$PYTHON_CMD\" scripts/studies/run_scale_study.py --evaluator \"$EVALUATOR_FLAG\" --epsilon $eps --multiplier $mult --control-points $pts --workspace-dir \"$workspace_dir\" --study-name \"$study_name\" $RESUME_FLAG; exec bash'"
    sleep 0.5
done

echo "All ${#configs[@]} studies spawned in tmux session '$SESSION_NAME'."
sleep 1
tmux attach-session -t "$SESSION_NAME"
