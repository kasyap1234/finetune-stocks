#!/bin/bash
# =============================================================================
# ERNIE 4.5 Fine-tuning Training Script
# Runs training in background with nohup so it continues even if terminal closes
# =============================================================================

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/outputs/ernie-indian-stocks-v1"
LOG_FILE="${SCRIPT_DIR}/training_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${SCRIPT_DIR}/training.pid"

# Training parameters
NUM_EPOCHS=4
BATCH_SIZE=8
GRADIENT_ACCUMULATION_STEPS=4
LEARNING_RATE=2e-4
MAX_SEQ_LENGTH=4096

echo "=============================================================="
echo "ERNIE 4.5 Fine-tuning - Background Training"
echo "=============================================================="
echo ""
echo "Configuration:"
echo "  Output directory: ${OUTPUT_DIR}"
echo "  Log file: ${LOG_FILE}"
echo "  Epochs: ${NUM_EPOCHS}"
echo "  Batch size: ${BATCH_SIZE}"
echo "  Gradient accumulation: ${GRADIENT_ACCUMULATION_STEPS}"
echo "  Effective batch size: $((BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))"
echo "  Learning rate: ${LEARNING_RATE}"
echo "  Max sequence length: ${MAX_SEQ_LENGTH}"
echo ""

# Check if training is already running
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo "WARNING: Training already running with PID $OLD_PID"
        echo "To stop it: kill $OLD_PID"
        echo "To force new training: rm $PID_FILE"
        exit 1
    else
        echo "Removing stale PID file..."
        rm "$PID_FILE"
    fi
fi

# Activate virtual environment if it exists
if [ -d "${SCRIPT_DIR}/.venv" ]; then
    source "${SCRIPT_DIR}/.venv/bin/activate"
    echo "Activated virtual environment: ${SCRIPT_DIR}/.venv"
elif [ -d "${SCRIPT_DIR}/venv" ]; then
    source "${SCRIPT_DIR}/venv/bin/activate"
    echo "Activated virtual environment: ${SCRIPT_DIR}/venv"
fi

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo ""
echo "Starting training in background..."
echo "Log file: ${LOG_FILE}"
echo ""

# Run training with nohup in background
nohup python3 "${SCRIPT_DIR}/scripts/finetune.py" \
    --num-epochs ${NUM_EPOCHS} \
    --batch-size ${BATCH_SIZE} \
    --gradient-accumulation-steps ${GRADIENT_ACCUMULATION_STEPS} \
    --learning-rate ${LEARNING_RATE} \
    --max-seq-length ${MAX_SEQ_LENGTH} \
    --output-dir "${OUTPUT_DIR}" \
    > "${LOG_FILE}" 2>&1 &

# Save PID
TRAINING_PID=$!
echo $TRAINING_PID > "$PID_FILE"

echo "=============================================================="
echo "Training started in background!"
echo "=============================================================="
echo ""
echo "Process ID: ${TRAINING_PID}"
echo "PID file: ${PID_FILE}"
echo ""
echo "Useful commands:"
echo "  - View live logs:    tail -f ${LOG_FILE}"
echo "  - Check if running:  ps -p ${TRAINING_PID}"
echo "  - Stop training:     kill ${TRAINING_PID}"
echo "  - Check GPU usage:   watch -n 1 nvidia-smi"
echo ""
echo "Training will continue even if you close the terminal!"
echo "=============================================================="

# Show first few lines of log after a short delay
sleep 3
echo ""
echo "Initial log output (waiting for imports and model loading...):"
echo "--------------------------------------------------------------"
tail -n 20 "${LOG_FILE}"
echo ""
echo "(Use 'tail -f ${LOG_FILE}' to follow the full log)"
