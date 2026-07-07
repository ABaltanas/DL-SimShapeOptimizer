#!/bin/bash

# Ensure we are in the project root directory
cd "$(dirname "$0")/.."
PROJECT_ROOT="$PWD"

SESSION_NAME="cfd_studies"

echo "=========================================================="
echo "Preparing to launch 7 CFD scale studies in tmux..."
echo "Project Root: $PROJECT_ROOT"
echo "Session Name: $SESSION_NAME"
echo "=========================================================="

# Check if we are already inside a tmux session
if [ -n "$TMUX" ]; then
    echo "Error: You are already inside a tmux session. Please exit it first to launch the nested studies session."
    exit 1
fi

# Kill any existing session with the same name
tmux kill-session -t "$SESSION_NAME" 2>/dev/null

# Define the 7 study configurations: epsilon multiplier control_points window_name
configs=(
    "5 1 6   eps5_m1_p6"
    "5 1 12  eps5_m1_p12"
    "5 2 6   eps5_m2_p6"
    "5 2 12  eps5_m2_p12"
    "2 2 6   eps2_m2_p6"
    "2 2 12  eps2_m2_p12"
    "8 2 12  eps8_m2_p12"
)

# Detect if we should resume from existing checkpoints
RESUME_FLAG=""
if [ "$1" = "--resume" ]; then
    RESUME_FLAG="--resume"
    echo "Resuming studies from existing checkpoints..."
fi

# Start the first window and create the session
read -r eps mult pts win_name <<< "${configs[0]}"
study_name="epsilonParam${eps}_candidateMultiplayer${mult}_controlPointsNumber${pts}"
workspace_dir="tmp/workspace_eps${eps}_mult${mult}_pts${pts}"

echo "  -> Spawning first window: $win_name ($study_name)"

# Start session in detached mode (-d)
tmux new-session -d -s "$SESSION_NAME" -n "$win_name" -c "$PROJECT_ROOT" \
    "bash -c 'source .venv/bin/activate && python scripts/run_factor_scale_study.py --epsilon $eps --multiplier $mult --control-points $pts --workspace-dir \"$workspace_dir\" --study-name \"$study_name\" $RESUME_FLAG; exec bash'"

# Spawn the remaining windows
for ((i=1; i<${#configs[@]}; i++)); do
    read -r eps mult pts win_name <<< "${configs[$i]}"
    study_name="epsilonParam${eps}_candidateMultiplayer${mult}_controlPointsNumber${pts}"
    workspace_dir="tmp/workspace_eps${eps}_mult${mult}_pts${pts}"
    
    echo "  -> Spawning window $i: $win_name ($study_name)"
    
    tmux new-window -t "$SESSION_NAME" -n "$win_name" -c "$PROJECT_ROOT" \
        "bash -c 'source .venv/bin/activate && python scripts/run_factor_scale_study.py --epsilon $eps --multiplier $mult --control-points $pts --workspace-dir \"$workspace_dir\" --study-name \"$study_name\" $RESUME_FLAG; exec bash'"
        
    sleep 0.5
done

echo "=========================================================="
echo "All 7 studies spawned in tmux session '$SESSION_NAME'."
echo "Attaching to the session now..."
echo "Use 'Ctrl+B' followed by a number (0-6) to switch windows."
echo "Use 'Ctrl+B' then 'd' to detach from the session."
echo "=========================================================="

sleep 1
tmux attach-session -t "$SESSION_NAME"
