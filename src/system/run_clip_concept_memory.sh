#!/bin/bash
# Bateria completa para avaliar Memória de Conceitos (Drift Recorrente sem Oráculo)
# em LoRA-CLIP no CIFAR-100 (Dirichlet alpha=0.1, 1 época local, 20 clientes, 50 rodadas)
# com o drift gradual periódico alinhado para iniciar também na rodada 5.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

SIMULATIONS="${1:-1}"
ROUNDS="${2:-50}"
DATASET="${DATASET:-Cifar100}"
ALPHA="${ALPHA:-0.1}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-1}"
PARTITION_SEED="${PARTITION_SEED:-42}"
DRIFT_TRANSFORM="${DRIFT_TRANSFORM:-label_swap}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
CLIENTS_PER_ROUND="${CLIENTS_PER_ROUND:-5}"
MAX_CLIENTS="${MAX_CLIENTS:-20}"
SEED="${SEED:-42}"

ASTRA_MU="${ASTRA_MU:-0.01}"
ASTRA_ALPHA="${ASTRA_ALPHA:-0.2}"
ASTRA_TEMPERATURE="${ASTRA_TEMPERATURE:-3.0}"
ASTRA_BOOT_ROUNDS="${ASTRA_BOOT_ROUNDS:-10}"
ASTRA_INTERVAL="${ASTRA_INTERVAL:-2}"

CONCEPT_MEMORY_K="${CONCEPT_MEMORY_K:-4}"
DETECT_THR="${DETECT_THR:-0.50}"
MEMORY_TAU="${MEMORY_TAU:-0.50}"
PROBE_SAMPLES="${PROBE_SAMPLES:-128}"

DS_TAG="$(echo "$DATASET" | tr '[:upper:]' '[:lower:]')"
EXP_CM_ABRUPT="${EXP_CM_ABRUPT:-clip_conceptmem_${DS_TAG}_a${ALPHA}_e${LOCAL_EPOCHS}_abrupt_drift}"
EXP_CM_GRADUAL="${EXP_CM_GRADUAL:-clip_conceptmem_${DS_TAG}_a${ALPHA}_e${LOCAL_EPOCHS}_gradual_r5_drift}"
EXP_FA_GRADUAL_R5="${EXP_FA_GRADUAL_R5:-clip_astra_${DS_TAG}_a${ALPHA}_e${LOCAL_EPOCHS}_gradual_r5_drift}"
EXP_ASTRA_GRADUAL_R5="${EXP_ASTRA_GRADUAL_R5:-clip_astrafl_${DS_TAG}_a${ALPHA}_e${LOCAL_EPOCHS}_gradual_r5_drift}"

echo "================================================================="
echo " BENCHMARK CONCEPT MEMORY (RECURRENT DRIFT) + GRADUAL R5 ALIGNED"
echo " Dataset: $DATASET | alpha=$ALPHA | local_epochs=$LOCAL_EPOCHS"
echo " Concept Memory: K=$CONCEPT_MEMORY_K | thr=$DETECT_THR | tau=$MEMORY_TAU"
echo " Rodadas: $ROUNDS | Clientes: $CLIENTS_PER_ROUND/$MAX_CLIENTS"
echo " Data/Hora de Início: $(date)"
echo "================================================================="

# -----------------------------------------------------------------
# [1/4] ASTRA-FL + CONCEPT MEMORY — ABRUPTO (L=5, inicia na rodada 5)
# -----------------------------------------------------------------
echo ""
echo "================================================================="
echo " [1/4] ASTRA-FL + CONCEPT MEMORY — ABRUPTO ($EXP_CM_ABRUPT)"
echo " Data/Hora: $(date)"
echo "================================================================="
./run.sh \
    --partition-source astra \
    --dirichlet-alpha "$ALPHA" \
    --partition-seed "$PARTITION_SEED" \
    --drift-transform "$DRIFT_TRANSFORM" \
    -d "$DATASET" \
    --model clip \
    --astra \
    --astra-mu "$ASTRA_MU" \
    --astra-alpha "$ASTRA_ALPHA" \
    --astra-temperature "$ASTRA_TEMPERATURE" \
    --astra-boot-rounds "$ASTRA_BOOT_ROUNDS" \
    --astra-interval "$ASTRA_INTERVAL" \
    --astra-local-epochs "$LOCAL_EPOCHS" \
    --concept-memory "$CONCEPT_MEMORY_K" \
    --drift-detect-threshold "$DETECT_THR" \
    --memory-tau "$MEMORY_TAU" \
    --memory-probe-samples "$PROBE_SAMPLES" \
    --clients "$CLIENTS_PER_ROUND" \
    --max-clients "$MAX_CLIENTS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --local-epochs "$LOCAL_EPOCHS" \
    --rounds "$ROUNDS" \
    --simulations "$SIMULATIONS" \
    --seed "$SEED" \
    --drift \
    --drift-type abrupt \
    --drift-freq 5 \
    --drift-clients all \
    --global-eval both \
    --deterministic-selection \
    --exp-name "$EXP_CM_ABRUPT" \
    --auto-next

uv run python plot/plot_astra_benchmark.py --exp-name "$EXP_CM_ABRUPT" || true

# -----------------------------------------------------------------
# [2/4] ASTRA-FL + CONCEPT MEMORY — GRADUAL (L=5, inicia na rodada 5)
# -----------------------------------------------------------------
echo ""
echo "================================================================="
echo " [2/4] ASTRA-FL + CONCEPT MEMORY — GRADUAL R5 ($EXP_CM_GRADUAL)"
echo " Data/Hora: $(date)"
echo "================================================================="
./run.sh \
    --partition-source astra \
    --dirichlet-alpha "$ALPHA" \
    --partition-seed "$PARTITION_SEED" \
    --drift-transform "$DRIFT_TRANSFORM" \
    -d "$DATASET" \
    --model clip \
    --astra \
    --astra-mu "$ASTRA_MU" \
    --astra-alpha "$ASTRA_ALPHA" \
    --astra-temperature "$ASTRA_TEMPERATURE" \
    --astra-boot-rounds "$ASTRA_BOOT_ROUNDS" \
    --astra-interval "$ASTRA_INTERVAL" \
    --astra-local-epochs "$LOCAL_EPOCHS" \
    --concept-memory "$CONCEPT_MEMORY_K" \
    --drift-detect-threshold "$DETECT_THR" \
    --memory-tau "$MEMORY_TAU" \
    --memory-probe-samples "$PROBE_SAMPLES" \
    --clients "$CLIENTS_PER_ROUND" \
    --max-clients "$MAX_CLIENTS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --local-epochs "$LOCAL_EPOCHS" \
    --rounds "$ROUNDS" \
    --simulations "$SIMULATIONS" \
    --seed "$SEED" \
    --drift \
    --drift-type gradual \
    --drift-freq 5 \
    --drift-clients all \
    --global-eval both \
    --deterministic-selection \
    --blend-gradual-eval \
    --exp-name "$EXP_CM_GRADUAL" \
    --auto-next

uv run python plot/plot_astra_benchmark.py --exp-name "$EXP_CM_GRADUAL" || true
uv run python plot/plot_astra_diagnostics.py \
    --abrupt-exp "$EXP_CM_ABRUPT" \
    --gradual-exp "$EXP_CM_GRADUAL" || true

# -----------------------------------------------------------------
# [3/4] BASELINE FEDAVG — GRADUAL R5 ALINHADO (inicia na rodada 5)
# -----------------------------------------------------------------
echo ""
echo "================================================================="
echo " [3/4] BASELINE FEDAVG — GRADUAL R5 ($EXP_FA_GRADUAL_R5)"
echo " Data/Hora: $(date)"
echo "================================================================="
./run.sh \
    --partition-source astra \
    --dirichlet-alpha "$ALPHA" \
    --partition-seed "$PARTITION_SEED" \
    --drift-transform "$DRIFT_TRANSFORM" \
    -d "$DATASET" \
    --model clip \
    --clients "$CLIENTS_PER_ROUND" \
    --max-clients "$MAX_CLIENTS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --local-epochs "$LOCAL_EPOCHS" \
    --rounds "$ROUNDS" \
    --simulations "$SIMULATIONS" \
    --seed "$SEED" \
    --drift \
    --drift-type gradual \
    --drift-freq 5 \
    --drift-clients all \
    --global-eval both \
    --deterministic-selection \
    --blend-gradual-eval \
    --exp-name "$EXP_FA_GRADUAL_R5" \
    --auto-next

uv run python plot/plot_astra_benchmark.py --exp-name "$EXP_FA_GRADUAL_R5" || true

# -----------------------------------------------------------------
# [4/4] ASTRA-FL (SEM MEMÓRIA) — GRADUAL R5 ALINHADO (inicia na rodada 5)
# -----------------------------------------------------------------
echo ""
echo "================================================================="
echo " [4/4] ASTRA-FL — GRADUAL R5 ($EXP_ASTRA_GRADUAL_R5)"
echo " Data/Hora: $(date)"
echo "================================================================="
./run.sh \
    --partition-source astra \
    --dirichlet-alpha "$ALPHA" \
    --partition-seed "$PARTITION_SEED" \
    --drift-transform "$DRIFT_TRANSFORM" \
    -d "$DATASET" \
    --model clip \
    --astra \
    --astra-mu "$ASTRA_MU" \
    --astra-alpha "$ASTRA_ALPHA" \
    --astra-temperature "$ASTRA_TEMPERATURE" \
    --astra-boot-rounds "$ASTRA_BOOT_ROUNDS" \
    --astra-interval "$ASTRA_INTERVAL" \
    --astra-local-epochs "$LOCAL_EPOCHS" \
    --clients "$CLIENTS_PER_ROUND" \
    --max-clients "$MAX_CLIENTS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --local-epochs "$LOCAL_EPOCHS" \
    --rounds "$ROUNDS" \
    --simulations "$SIMULATIONS" \
    --seed "$SEED" \
    --drift \
    --drift-type gradual \
    --drift-freq 5 \
    --drift-clients all \
    --global-eval both \
    --deterministic-selection \
    --blend-gradual-eval \
    --exp-name "$EXP_ASTRA_GRADUAL_R5" \
    --auto-next

uv run python plot/plot_astra_benchmark.py --exp-name "$EXP_ASTRA_GRADUAL_R5" || true

echo "[INFO] Gerando gráficos comparativos 7-way e diagnósticos de recuperação..."
uv run python plot/plot_astra_7way_memory_comparison.py || true

echo ""
echo "================================================================="
echo " BATERIA COMPLETA CONCLUÍDA COM SUCESSO!"
echo " Data/Hora de Término: $(date)"
echo "================================================================="

