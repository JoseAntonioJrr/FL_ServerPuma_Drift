#!/bin/bash
# Controlled ASTRA/PUMA pilot for quantization-aware distillation.
# Usage: METHOD=baseline|qat|qad|qad_hybrid|qad_qrpk ./run_qad_pilot.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

METHOD="${METHOD:-qad}"
BITS="${BITS:-8}"
PRUNE="${PRUNE:-1}"
ROUNDS="${ROUNDS:-20}"
DRIFT_ROUND="${DRIFT_ROUND:-10}"
CLIENTS="${CLIENTS_PER_ROUND:-5}"
MAX_CLIENTS="${MAX_CLIENTS:-20}"
SIMULATIONS="${SIMULATIONS:-1}"
SEED="${SEED:-42}"
TRANSPORT_QUANT="${TRANSPORT_QUANT:-0}"

# Default to the first ten clients in full runs, but never reference a client
# outside the configured smoke-test population.
if [ "$MAX_CLIENTS" -lt 10 ]; then
    DEFAULT_DRIFT_CLIENTS="0-$((MAX_CLIENTS - 1))"
else
    DEFAULT_DRIFT_CLIENTS="0-9"
fi
DRIFT_CLIENTS="${DRIFT_CLIENTS:-$DEFAULT_DRIFT_CLIENTS}"

OBJECTIVE="astra"
FAKE_BITS=0
CE_WEIGHT=0.0
DISTANCE=0.0
case "$METHOD" in
    baseline) ;;
    qat) OBJECTIVE="ce"; FAKE_BITS="$BITS" ;;
    qad) OBJECTIVE="qad"; FAKE_BITS="$BITS" ;;
    qad_hybrid) OBJECTIVE="qad"; FAKE_BITS="$BITS"; CE_WEIGHT=1.0 ;;
    qad_qrpk) OBJECTIVE="qad"; FAKE_BITS="$BITS"; CE_WEIGHT=1.0; DISTANCE=1.0 ;;
    *) echo "Unknown METHOD=$METHOD"; exit 2 ;;
esac

EXP_NAME="${EXP_NAME:-qad_pilot_${METHOD}_w${BITS}_prune${PRUNE}}"

# A faithful QAD teacher must be the float global snapshot. If int8 transport
# is enabled, that snapshot has already been quantized before reaching the
# client. Keep transport quantization as a separate follow-up ablation.
TRANSPORT_FLAG="--no-quant"
if [ "$TRANSPORT_QUANT" = "1" ]; then
    TRANSPORT_FLAG=""
fi

./run.sh \
    --partition-source astra \
    -d Cifar10 \
    --dirichlet-alpha 0.1 \
    --partition-seed 42 \
    --drift \
    --drift-transform label_swap \
    --drift-type abrupt \
    --drift-round "$DRIFT_ROUND" \
    --drift-clients "$DRIFT_CLIENTS" \
    --drift-seed 1234 \
    --model cnn \
    --astra \
    --rounds "$ROUNDS" \
    --clients "$CLIENTS" \
    --max-clients "$MAX_CLIENTS" \
    --batch-size 32 \
    --prune "$PRUNE" \
    --ala 1 \
    $TRANSPORT_FLAG \
    --global-eval both \
    --deterministic-selection \
    --train-augment astra \
    --local-objective "$OBJECTIVE" \
    --fake-quant-bits "$FAKE_BITS" \
    --eval-quant-bits "$BITS" \
    --fake-quant-layers all \
    --qad-beta 1.0 \
    --qad-temperature 1.0 \
    --qad-ce-weight "$CE_WEIGHT" \
    --bin-distance-strength "$DISTANCE" \
    --seed "$SEED" \
    --simulations "$SIMULATIONS" \
    --exp-name "$EXP_NAME" \
    --auto-next \
    "$@"
