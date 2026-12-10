#!/bin/bash
# Plano A (robusto, v3): compara baseline/QAT/QAD-híbrido/ASTRA-quantization-aware
# Foco: comparação de Knowledge Distillation / objetivo local (SEM drift por padrão).
# Usa 5 simulações (seeds 42,1042,2042,3042,4042).
#
# Uso (servidor):
#   cd ~/pumadrift/FL_ServerPuma_Drift/src/system
#   git fetch origin && git switch joao_quantization && git pull --ff-only origin joao_quantization
#   nohup ./run_qad_v3_planA.sh > qad_v3_planA.log 2>&1 & disown
#
# Variáveis opcionais:
#   PRUNE=0|1            (default: 0 = isolamento limpo)
#   SIMULATIONS=5        (default: 5)
#   SEED=42              (default: 42; run.sh deriva seeds por simulação)
#   BITS=8               (default: 8)
#   ROUNDS=20            (default: 20)
#   CLIENTS_PER_ROUND=5  (default: 5)
#   MAX_CLIENTS=20       (default: 20)
#   USE_DRIFT=0|1        (default: 0 = sem drift; 1 = label_swap abrupto)
#   DRIFT_ROUND=10       (default: 10, só se USE_DRIFT=1)
#   METHODS="baseline qat qad_hybrid astra_qat"  (default: os 4 do plano A)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

PRUNE="${PRUNE:-0}"
SIMULATIONS="${SIMULATIONS:-5}"
SEED="${SEED:-42}"
BITS="${BITS:-8}"
ROUNDS="${ROUNDS:-20}"
DRIFT_ROUND="${DRIFT_ROUND:-10}"
CLIENTS="${CLIENTS_PER_ROUND:-5}"
MAX_CLIENTS="${MAX_CLIENTS:-20}"
USE_DRIFT="${USE_DRIFT:-0}"
METHODS="${METHODS:-baseline qat qad_hybrid astra_qat}"

if [ "$MAX_CLIENTS" -lt 10 ]; then
    DEFAULT_DRIFT_CLIENTS="0-$((MAX_CLIENTS - 1))"
else
    DEFAULT_DRIFT_CLIENTS="0-9"
fi
DRIFT_CLIENTS="${DRIFT_CLIENTS:-$DEFAULT_DRIFT_CLIENTS}"

DRIFT_ARGS=()
DRIFT_TAG="nodrift"
GLOBAL_EVAL="orig"
if [ "$USE_DRIFT" = "1" ]; then
    DRIFT_ARGS=(--drift --drift-transform label_swap --drift-type abrupt --drift-round "$DRIFT_ROUND" --drift-clients "$DRIFT_CLIENTS" --drift-seed 1234)
    DRIFT_TAG="drift_r${DRIFT_ROUND}"
    GLOBAL_EVAL="both"
fi

echo "============================================"
echo " QAD v3 - Plano A (matriz robusta, KD)"
echo "============================================"
echo " methods=$METHODS"
echo " prune=$PRUNE simulations=$SIMULATIONS seed_base=$SEED bits=$BITS"
echo " rounds=$ROUNDS use_drift=$USE_DRIFT drift_tag=$DRIFT_TAG global_eval=$GLOBAL_EVAL"
echo " clients_per_round=$CLIENTS max_clients=$MAX_CLIENTS"
echo "============================================"

run_one() {
    local METHOD="$1"
    local OBJECTIVE="astra"
    local FAKE_BITS=0
    local CE_WEIGHT=0.0
    local DISTANCE=0.0

    case "$METHOD" in
        baseline)
            OBJECTIVE="astra"; FAKE_BITS=0 ;;
        qat)
            OBJECTIVE="ce"; FAKE_BITS="$BITS" ;;
        qad_hybrid)
            # Híbrido QAD: CE + KL(teacher global congelado) + proximal, forward fake-quant.
            OBJECTIVE="qad"; FAKE_BITS="$BITS"; CE_WEIGHT=1.0 ;;
        astra_qat)
            # ASTRA quantization-aware (candidato principal): loss original do ASTRA
            # (CE + proximal + KD curricular) com forward fake-quantizado.
            OBJECTIVE="astra"; FAKE_BITS="$BITS" ;;
        qad_qrpk)
            # Ablação opcional (QRPK = híbrido + modulação por distância de bin).
            OBJECTIVE="qad"; FAKE_BITS="$BITS"; CE_WEIGHT=1.0; DISTANCE=1.0 ;;
        *)
            echo "Unknown METHOD=$METHOD"; exit 2 ;;
    esac

    local EXP_NAME="qad_v3_${DRIFT_TAG}_${METHOD}_w${BITS}_prune${PRUNE}"
    echo ""
    echo ">>> [$(date '+%F %T')] START method=$METHOD exp=$EXP_NAME objective=$OBJECTIVE fake_bits=$FAKE_BITS ce=$CE_WEIGHT dist=$DISTANCE"
    local LOG="../../${EXP_NAME}.log"

    ./run.sh \
        --partition-source astra \
        -d Cifar10 \
        --dirichlet-alpha 0.1 \
        --partition-seed 42 \
        ${DRIFT_ARGS[@]+"${DRIFT_ARGS[@]}"} \
        --model cnn \
        --astra \
        --rounds "$ROUNDS" \
        --clients "$CLIENTS" \
        --max-clients "$MAX_CLIENTS" \
        --batch-size 32 \
        --prune "$PRUNE" \
        --ala 1 \
        --no-quant \
        --global-eval "$GLOBAL_EVAL" \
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
        --auto-next 2>&1 | tee "$LOG"

    echo "<<< [$(date '+%F %T')] DONE method=$METHOD (log: $LOG)"
    # Pausa curta para evitar colisão de porta/recursos entre métodos.
    sleep 5
}

for M in $METHODS; do
    run_one "$M"
done

echo ""
echo "============================================"
echo " Plano A concluído. Resultados em src/results/qad_v3_${DRIFT_TAG}_*_w${BITS}_prune${PRUNE}/"
echo " Resumo:"
echo "   cd src && uv run python system/analyze_qad_pilot.py results/qad_v3_${DRIFT_TAG}_*_w${BITS}_prune${PRUNE} --output system/qad_v3_${DRIFT_TAG}_prune${PRUNE}_summary.csv"
echo "============================================"
