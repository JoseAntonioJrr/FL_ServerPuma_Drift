#!/bin/bash

# =============================================================================
# run.sh — Script principal para execução de simulações de Federated Learning
#
# Uso: ./run.sh [opções]
# Execute ./run.sh --help para ver todos os argumentos disponíveis.
# =============================================================================

# Define script directory for cross-platform path resolution
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR" || exit 1

# Trap para garantir limpeza da sessão tmux caso o usuário cancele com Ctrl+C
trap 'echo -e "\n[INFO] Cancelamento detectado. Encerrando sessão tmux: $SESSION_NAME..."; tmux kill-session -t "$SESSION_NAME" 2>/dev/null; exit 1' INT TERM

# Hugging Face: modo offline por padrão para evitar chamadas de rede redundantes a cada cliente/servidor
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-0}

# Previne que o PyTorch tente usar todos os núcleos (100+ threads) para cada um dos clientes, o que causa Thrashing
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# Compilador C: necessário para o Triton (JIT de kernels CUDA em modelos Transformers)
# if [ -z "$CC" ] && ! command -v cc &>/dev/null && ! command -v gcc &>/dev/null; then
#     echo "[ERRO] Compilador C (gcc/cc) não encontrado. Ele é essencial para o JIT do Triton/PyTorch."
#     echo "Instale-o usando seu gerenciador de pacotes (ex: sudo apt install build-essential)."
#     exit 1
# fi

# ---- Valores Padrão ----

# Rede
HOST="localhost"
PORT=9500

# Sessão
SESSION_NAME="fl_puma"

# Treinamento
CLIENT_COUNT=2
ROUNDS=5
DATASET="MNIST"
BATCH_SIZE=8
GRAD_ACCUM=4
MAX_CLIENTS=25
SIMULATIONS=1
START_RUN=1
EXP_NAME_OVERRIDE=""
AUTO_NEXT=0
SEED=42

# Modelo
MODEL="cnn"
STRATEGY="lora"
RANK=8
CONFIG_FILE=""

# Dispositivo
DEVICE="cuda"
DEVICE_ID="0"
CUSTOM_DID=0
USE_CPU=0

# Pruning
PRUNE=1
PRUNE_FREQ=0
SORA_PRUNE=0

# ALA
ALA=1

# Arquitetura (CNN)
IN_FEATURES=3
DIM=1600
NUM_CLASSES=10
CUSTOM_NUM_CLASSES=0
TEST_CLIENT_IDX=0

# PaCA
PACA=12
CUSTOM_PACA=0
ADAPTIVE_PACA=0
RANDOM_PACA=0
PACA_MIN=1
PACA_MAX=12
CUSTOM_PACA_MAX=0
PACA_LIST=""
ADAPTIVE_PACA_MIN=""
ADAPTIVE_PACA_COOLDOWN=""
ANNEALING_RATIO=""

# Rank Adaptativo
ADAPTIVE_RANK=0
ADAPTIVE_RANK_MIN=2
ADAPTIVE_RANK_MAX=8

# Persistência de Modelo
WEIGHTS_DIR="saved_weights"
SAVE_MODEL_FLAG=""
LOAD_MODEL_FLAG=""

# Otimização de Avaliação
SKIP_POST_EVAL=0
SKIP_TRAIN_EVAL=0

# Delta Coding (LHDQ)
DELTA_CODING=0

# Concept Drift
DRIFT=0
DRIFT_TYPE="abrupt"
DRIFT_ROUND=10
DRIFT_LENGTH=5
DRIFT_CLIENTS="0"
DRIFT_FREQ=0
BALANCE_PARAM="-"

# Particionamento ASTRA / ASTRA Training / Reprodutibilidade
PARTITION_SOURCE="puma"
DIRICHLET_ALPHA="0.1"
PARTITION_SEED="42"
DRIFT_TRANSFORM=""
DRIFT_SEED="1234"
NOISE_STD="0.25"
REGENERATE_DATA=0
LEARNING_RATE=""
LOCAL_EPOCHS=""

ASTRA=0
ASTRA_MU="0.01"
ASTRA_ALPHA="0.2"
ASTRA_TEMPERATURE="3.0"
ASTRA_BOOT_ROUNDS="10"
ASTRA_INTERVAL="2"
ASTRA_LOCAL_EPOCHS="5"

GLOBAL_EVAL="clients"
DETERMINISTIC_SELECTION=0
BLEND_GRADUAL_EVAL=0
TRAIN_AUGMENT="none"
NO_QUANT=0
CLIENT_SEED=0
LOCAL_OBJECTIVE="astra"
FAKE_QUANT_BITS=0
EVAL_QUANT_BITS=""
FAKE_QUANT_LAYERS="all"
QAD_BETA="1.0"
QAD_TEMPERATURE="1.0"
QAD_CE_WEIGHT="0.0"
QAD_MU="0.0"
BIN_DISTANCE_STRENGTH="0.0"

# ---- Função de Ajuda ----
show_help() {
    cat << 'EOF'
Uso: ./run.sh [opções]

Opções de Rede:
  -h, --host <host>           Host do servidor (padrão: localhost)
  -p, --port <port>           Porta do servidor (padrão: 9500)

Opções de Sessão:
  -s, --session <nome>        Nome da sessão tmux (padrão: fl_puma)
  --auto-next                 Não pausar entre simulações

Opções de Treinamento:
  -c, --clients <n>           Número de clientes (padrão: 2)
  -r, --rounds <n>            Número de rodadas (padrão: 5)
  -d, --dataset <nome>        Dataset: Nome do dataset (deve existir um generate_Nome.py) (padrão: MNIST)
  --batch-size <n>            Tamanho do batch (padrão: 32)
  --max-clients <n>           Máximo de clientes permitidos (padrão: 22)
  --simulations <n>           Número de simulações (padrão: 1)
  --start-run <n>             Índice da primeira simulação (padrão: 1)
  --exp-name <nome>           Nome customizado do experimento
  --seed <n>                  Seed para amostragem determinística de clientes por round (padrão: 42)

Opções de Modelo:
  -m, --model <tipo>          Modelo: cnn ou clip (padrão: cnn)
  --strategy <tipo>           Estratégia: lora, sora_with_schedule, etc. (padrão: lora)
  --rank <n>                  Rank do LoRA/SoRA (padrão: 8)
  --config <path>             Caminho do YAML de config CLIP (padrão: lora_clip/train_config.yml)

Opções de Dispositivo:
  --device <tipo>             Dispositivo: cuda, cpu, mps (padrão: auto-detectado)
  -did, --device-id <id>      ID da GPU (padrão: 0)
  --cpu                       Forçar uso de CPU

Opções de Pruning:
  --prune <0|1>               Habilitar pruning (padrão: 1)
  --prune-freq <n>            Frequência de pruning (padrão: 1)
  --sora-prune                Habilitar pruning SoRA

Opções de ALA:
  --ala <0|1>                 0=FedALA, 1=FedAvg (padrão: 1)

Opções de Arquitetura (CNN):
  --in-features <n>           Canais de entrada (padrão: 3)
  --dim <n>                   Dimensão intermediária (padrão: 1600)
  --num-classes <n>           Número de classes (padrão: 10)
  -t, --test-client-idx <n>   Índice do cliente de teste (padrão: 0)

Opções de PaCA:
  --paca <n>                  Valor fixo de PaCA (padrão: 12)
  --adaptive-paca             Habilitar PaCA adaptativo no servidor
  --random-paca               PaCA aleatório por cliente (entre --paca-min e --paca-max)
  --paca-min <n>              PaCA mínimo para modo aleatório (padrão: 1)
  --paca-max <n>              PaCA máximo para modo aleatório (padrão: 12)
  --paca-list <lista>         Lista de PaCA por cliente (ex: "4,8,12")

Opções de Concept Drift:
  --drift                     Habilitar simulação de Concept Drift temporal
  --drift-type <abrupt|gradual> Tipo de transição (padrão: abrupt)
  --drift-round <n>           Rodada de injeção/início do drift (padrão: 10)
  --drift-length <n>          Duração em rodadas da transição gradual (padrão: 5)
  --drift-clients <lista|all> IDs dos clientes afetados (ex: "0", "0,1" ou "all", padrão: 0)
  --drift-freq <n>            Frequência (em rodadas) do drift periódico (padrão: 0)
  --drift-transform <tipo>    Transformação phase2: none, label_swap, cyclic_shift, class_shift, gaussian_noise

Opções ASTRA & Reprodutibilidade:
  --partition-source <puma|astra> Gerador de partição CIFAR-10/100 (padrão: puma)
  --dirichlet-alpha <val>     Alpha de Dirichlet para partição ASTRA (padrão: 0.1)
  --partition-seed <n>        Seed fixa da partição ASTRA (padrão: 42)
  --drift-seed <n>            Seed independente de ruído/testes/class_shift (padrão: 1234)
  --noise-std <val>           Desvio padrão do gaussian_noise (padrão: 0.25)
  --regenerate-data           Força regeneração mesmo se o manifesto bater
  --learning-rate <val>       Taxa de aprendizado local do cliente
  --local-epochs <n>          Sobrescreve épocas locais por rodada no cliente (CLIP/SLM/CNN)
  --astra                     Ativa treino ASTRA no servidor (CNN)
  --astra-mu <val>            Peso proximal mu (padrão: 0.01)
  --astra-alpha <val>         Alpha inicial de KD (padrão: 0.2)
  --astra-temperature <val>   Temperatura de KD (padrão: 3.0)
  --astra-boot-rounds <n>     Último índice 0-based da fase de fundação (padrão: 10)
  --astra-interval <n>        Intervalo de mentoria pós-fundação (padrão: 2)
  --astra-local-epochs <n>    Épocas locais no ASTRA (padrão: 5)
  --global-eval <modo>        Avaliação global: clients, official, both (padrão: clients)
  --deterministic-selection   Ordena clientes conectados por ID antes do sorteio
  --blend-gradual-eval        Avalia C-mix com mistura na janela gradual não-periódica
  --train-augment <none|astra> Augmentation de treino no cliente (padrão: none)
  --no-quant                  Desativa quantização int8 no transporte
  --local-objective <modo>    ce, astra ou qad (padrão: astra)
  --fake-quant-bits <n>       Bits simulados no forward local; 0 desativa
  --eval-quant-bits <n>       Bits usados na avaliação global (padrão: fake-quant-bits)
  --fake-quant-layers <modo>  all ou hidden (preserva primeira/última)
  --qad-beta <val>            Peso do KL no QAD (padrão: 1.0)
  --qad-temperature <val>     Temperatura do QAD (padrão: 1.0)
  --qad-ce-weight <val>       Peso CE; 0 executa QAD puro
  --qad-mu <val>              Proximal mu do QAD sem ASTRA (padrão: 0.0)
  --bin-distance-strength <v> Modulação QRPK-inspired; 0 desativa
  --client-seed               Ativa seed determinística por cliente (automático em --partition-source astra)

Opções de Rank Adaptativo:
  --adaptive-rank             Habilitar rank adaptativo no servidor
  --adaptive-rank-min <n>     Rank mínimo no rank adaptativo (padrão: 2)
  --adaptive-rank-max <n>     Rank máximo no rank adaptativo (padrão: 8)

Persistência de Modelo:
  --save [path]               Salvar modelo (path opcional, gera nome automático)
  --load [path]               Carregar modelo (path opcional, gera nome automático)

Otimização de Avaliação:
  --skip-post-eval            Pular todas as avaliações pós-treino (mantém apenas Global Model Test Acc)
  --skip-train-eval           Pular apenas a avaliação no conjunto de treino pós-treino

Compressão:
  --delta-coding              Ativa LHDQ (Low Huffman-coded Delta Quantization) em vez de int8

Outros:
  --help                      Exibir esta mensagem
EOF
    exit 0
}

# ---- Processamento de Argumentos ----
while [ $# -gt 0 ]; do
    case $1 in
        --help) show_help ;;

        # Rede
        -h|--host) HOST="$2"; shift 2 ;;
        -p|--port) PORT="$2"; shift 2 ;;

        # Sessão
        -s|--session) SESSION_NAME="$2"; shift 2 ;;
        --auto-next) AUTO_NEXT=1; shift 1 ;;

        # Treinamento
        -c|--clients) CLIENT_COUNT="$2"; shift 2 ;;
        -r|--rounds) ROUNDS="$2"; shift 2 ;;
        -d|--dataset) DATASET="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
        --max-clients) MAX_CLIENTS="$2"; shift 2 ;;
        --simulations) SIMULATIONS="$2"; shift 2 ;;
        --start-run) START_RUN="$2"; shift 2 ;;
        --exp-name) EXP_NAME_OVERRIDE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;

        # Modelo
        -m|--model) MODEL="$2"; shift 2 ;;
        --strategy) STRATEGY="$2"; shift 2 ;;
        --rank) RANK="$2"; shift 2 ;;
        --config) CONFIG_FILE="$2"; shift 2 ;;

        # Dispositivo
        --device) DEVICE="$2"; shift 2 ;;
        -did|--device-id) DEVICE_ID="$2"; CUSTOM_DID=1; shift 2 ;;
        --cpu) USE_CPU=1; shift 1 ;;

        # Pruning
        --prune) PRUNE="$2"; shift 2 ;;
        --prune-freq) PRUNE_FREQ="$2"; shift 2 ;;
        --sora-prune) SORA_PRUNE=1; shift 1 ;;

        # ALA
        --ala) ALA="$2"; shift 2 ;;

        # Arquitetura (CNN)
        --in-features) IN_FEATURES="$2"; shift 2 ;;
        --dim) DIM="$2"; shift 2 ;;
        --num-classes) NUM_CLASSES="$2"; CUSTOM_NUM_CLASSES=1; shift 2 ;;
        -t|--test-client-idx) TEST_CLIENT_IDX="$2"; shift 2 ;;

        # PaCA
        --paca) PACA="$2"; CUSTOM_PACA=1; shift 2 ;;
        --adaptive-paca) ADAPTIVE_PACA=1; shift 1 ;;
        --adaptive-paca-min) ADAPTIVE_PACA_MIN="$2"; shift 2 ;;
        --adaptive-paca-cooldown) ADAPTIVE_PACA_COOLDOWN="$2"; shift 2 ;;
        --annealing-ratio) ANNEALING_RATIO="$2"; shift 2 ;;
        --random-paca) RANDOM_PACA=1; shift 1 ;;
        --paca-min) PACA_MIN="$2"; shift 2 ;;
        --paca-max) PACA_MAX="$2"; CUSTOM_PACA_MAX=1; shift 2 ;;
        --paca-list) PACA_LIST="$2"; shift 2 ;;

        # Rank Adaptativo
        --adaptive-rank) ADAPTIVE_RANK=1; shift 1 ;;
        --adaptive-rank-min) ADAPTIVE_RANK_MIN="$2"; shift 2 ;;
        --adaptive-rank-max) ADAPTIVE_RANK_MAX="$2"; shift 2 ;;
        --allow-rank-upscale) ALLOW_RANK_UPSCALE=1; shift 1 ;;

        # Persistência de Modelo
        --save)
            if [[ ! $2 =~ ^- ]] && [[ -n $2 ]]; then
                SAVE_MODEL_PATH="$2"; shift 2
            else
                SAVE_MODEL_PATH="$WEIGHTS_DIR/${MODEL}_${STRATEGY}_rank${RANK}_prune${PRUNE}_freq${PRUNE_FREQ}_${DATASET}.pt"; shift 1
            fi
            SAVE_MODEL_FLAG="--save-model $SAVE_MODEL_PATH"
            ;;
        --load)
            if [[ ! $2 =~ ^- ]] && [[ -n $2 ]]; then
                LOAD_MODEL_PATH="$2"; shift 2
            else
                LOAD_MODEL_PATH="$WEIGHTS_DIR/${MODEL}_${STRATEGY}_rank${RANK}_prune${PRUNE}_freq${PRUNE_FREQ}_${DATASET}.pt"; shift 1
            fi
            LOAD_MODEL_FLAG="--load-model $LOAD_MODEL_PATH"
            ;;

        # Otimização de Avaliação
        --skip-post-eval) SKIP_POST_EVAL=1; shift 1 ;;
        --skip-train-eval) SKIP_TRAIN_EVAL=1; shift 1 ;;

        # Delta Coding (LHDQ)
        --delta-coding) DELTA_CODING=1; shift 1 ;;

        # Concept Drift & Balance
        --balance) BALANCE_PARAM="balance"; shift 1 ;;
        --drift) DRIFT=1; shift 1 ;;
        --drift-type) DRIFT_TYPE="$2"; shift 2 ;;
        --drift-round) DRIFT_ROUND="$2"; shift 2 ;;
        --drift-length) DRIFT_LENGTH="$2"; shift 2 ;;
        --drift-clients) DRIFT_CLIENTS="$2"; shift 2 ;;
        --drift-freq) DRIFT_FREQ="$2"; shift 2 ;;
        --drift-transform) DRIFT_TRANSFORM="$2"; shift 2 ;;

        # ASTRA & Reprodutibilidade
        --partition-source) PARTITION_SOURCE="$2"; shift 2 ;;
        --dirichlet-alpha) DIRICHLET_ALPHA="$2"; shift 2 ;;
        --partition-seed) PARTITION_SEED="$2"; shift 2 ;;
        --drift-seed) DRIFT_SEED="$2"; shift 2 ;;
        --noise-std) NOISE_STD="$2"; shift 2 ;;
        --regenerate-data) REGENERATE_DATA=1; shift 1 ;;
        --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
        --local-epochs) LOCAL_EPOCHS="$2"; shift 2 ;;
        --astra) ASTRA=1; shift 1 ;;
        --astra-mu) ASTRA_MU="$2"; shift 2 ;;
        --astra-alpha) ASTRA_ALPHA="$2"; shift 2 ;;
        --astra-temperature) ASTRA_TEMPERATURE="$2"; shift 2 ;;
        --astra-boot-rounds) ASTRA_BOOT_ROUNDS="$2"; shift 2 ;;
        --astra-interval) ASTRA_INTERVAL="$2"; shift 2 ;;
        --astra-local-epochs) ASTRA_LOCAL_EPOCHS="$2"; shift 2 ;;
        --global-eval) GLOBAL_EVAL="$2"; shift 2 ;;
        --deterministic-selection) DETERMINISTIC_SELECTION=1; shift 1 ;;
        --blend-gradual-eval) BLEND_GRADUAL_EVAL=1; shift 1 ;;
        --train-augment) TRAIN_AUGMENT="$2"; shift 2 ;;
        --no-quant) NO_QUANT=1; shift 1 ;;
        --client-seed) CLIENT_SEED=1; shift 1 ;;
        --local-objective) LOCAL_OBJECTIVE="$2"; shift 2 ;;
        --fake-quant-bits) FAKE_QUANT_BITS="$2"; shift 2 ;;
        --eval-quant-bits) EVAL_QUANT_BITS="$2"; shift 2 ;;
        --fake-quant-layers) FAKE_QUANT_LAYERS="$2"; shift 2 ;;
        --qad-beta) QAD_BETA="$2"; shift 2 ;;
        --qad-temperature) QAD_TEMPERATURE="$2"; shift 2 ;;
        --qad-ce-weight) QAD_CE_WEIGHT="$2"; shift 2 ;;
        --qad-mu) QAD_MU="$2"; shift 2 ;;
        --bin-distance-strength) BIN_DISTANCE_STRENGTH="$2"; shift 2 ;;

        *) echo "❌ Argumento desconhecido: $1"; exit 1 ;;
    esac
done

# ---- Auto-inferência de NUM_CLASSES por Dataset ----
if [ "$CUSTOM_NUM_CLASSES" -eq 0 ]; then
    case "$DATASET" in
        OxfordPets)   NUM_CLASSES=37 ;;
        DTD)          NUM_CLASSES=47 ;;
        FGVCAircraft) NUM_CLASSES=100 ;;
        Flowers102)   NUM_CLASSES=102 ;;
        Cifar100|Cifar100_drift|Cifar100_astra*) NUM_CLASSES=100 ;;
        Cifar10|Cifar10_drift|Cifar10_astra*|MNIST) NUM_CLASSES=10 ;;
    esac
fi

# ---- Auto-detecção de Dispositivo (GPU / MPS / CPU) ----
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
MPS_AVAILABLE=0
if [ "$(uname)" = "Darwin" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_CMD=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_CMD=python3
    fi
    if [ -n "$PYTHON_CMD" ]; then
        MPS_AVAILABLE=$($PYTHON_CMD -c 'import torch, sys
print(int(getattr(torch.backends.mps, "is_available", lambda: False)()))' 2>/dev/null || echo 0)
    fi
fi
MPS_AVAILABLE=${MPS_AVAILABLE:-0}

if [ "$USE_CPU" -eq 1 ]; then
    DEVICE="cpu"
    NUM_GPUS=0
elif [ "$DEVICE" = "mps" ] && [ "$MPS_AVAILABLE" -eq 1 ]; then
    NUM_GPUS=0
elif [ "$NUM_GPUS" -eq 0 ]; then
    if [ "$MPS_AVAILABLE" -eq 1 ]; then
        DEVICE="mps"
    else
        DEVICE="cpu"
    fi
else
    DEVICE="cuda"
fi

# ---- Validação ----
if [ "$MODEL" = "clip" ] || [ "$MODEL" = "slm" ]; then
    if [ -z "$CONFIG_FILE" ]; then
        if [ "$MODEL" = "slm" ]; then
            CONFIG_FILE="lora_slm/train_config.yml"
        elif [ "$MODEL" = "clip" ]; then
            CONFIG_FILE="lora_clip/train_config.yml"
        fi
    fi
    
    # Auto-ajuste de PaCA conforme o modelo (SLM=28 camadas, CLIP=12 camadas)
    if [ "$CUSTOM_PACA" -eq 0 ]; then
        if [ "$MODEL" = "slm" ]; then
            PACA=28
        elif [ "$MODEL" = "clip" ]; then
            PACA=12
        fi
    fi
    if [ "$CUSTOM_PACA_MAX" -eq 0 ]; then
        if [ "$MODEL" = "slm" ]; then
            PACA_MAX=28
        elif [ "$MODEL" = "clip" ]; then
            PACA_MAX=12
        fi
    fi
fi

if [ -z "$EVAL_QUANT_BITS" ]; then
    EVAL_QUANT_BITS="$FAKE_QUANT_BITS"
fi
if [ "$FAKE_QUANT_BITS" -ne 0 ] && { [ "$FAKE_QUANT_BITS" -lt 2 ] || [ "$FAKE_QUANT_BITS" -gt 16 ]; }; then
    echo "[ERRO] --fake-quant-bits deve ser 0 (desativado) ou estar entre 2 e 16."
    exit 1
fi
if [ "$EVAL_QUANT_BITS" -ne 0 ] && { [ "$EVAL_QUANT_BITS" -lt 2 ] || [ "$EVAL_QUANT_BITS" -gt 16 ]; }; then
    echo "[ERRO] --eval-quant-bits deve ser 0 ou estar entre 2 e 16."
    exit 1
fi
if [ "$LOCAL_OBJECTIVE" = "qad" ]; then
    if [ "$ASTRA" -ne 1 ]; then
        echo "[AVISO] QAD sem --astra: sem config ASTRA (mu proximal=0). Teacher global congelado + fake-quant ativos."
    fi
    if [ "$MODEL" != "cnn" ] && [ "$MODEL" != "clip" ] && [ "$MODEL" != "slm" ]; then
        echo "[ERRO] QAD suporta apenas --model cnn, clip ou slm."
        exit 1
    fi
    if [ "$MODEL" != "cnn" ]; then
        echo "[AVISO] QAD em $MODEL é experimental (validado principalmente em cnn)."
    fi
    if [ "$FAKE_QUANT_BITS" -eq 0 ]; then
        echo "[ERRO] QAD requer --fake-quant-bits >= 2."
        exit 1
    fi
fi
if [ "$BIN_DISTANCE_STRENGTH" != "0" ] && [ "$BIN_DISTANCE_STRENGTH" != "0.0" ] && [ "$FAKE_QUANT_BITS" -eq 0 ]; then
    echo "[ERRO] --bin-distance-strength requer fake quantization ativa."
    exit 1
fi

# ---- Exibição da Configuração ----
echo "===================================="
echo "[INFO] Configuração do Treinamento FL:"
echo "===================================="
echo "  Clientes: $CLIENT_COUNT | Rodadas: $ROUNDS | Simulações: $SIMULATIONS"
echo "  Dataset: $DATASET | Prune: $PRUNE"
echo "  ALA (0=FedALA, 1=FedAvg): $ALA"
if [ "$MODEL" = "clip" ]; then
    echo "  Modelo: CLIP | Estratégia: $STRATEGY | Config: $CONFIG_FILE"
elif [ "$MODEL" = "slm" ]; then
    echo "  Modelo: SLM (Qwen-VL) | Estratégia: $STRATEGY | Config: $CONFIG_FILE"
else
    echo "  Modelo: CNN Simples Padrão"
fi
echo "  Device: $DEVICE ($DEVICE_ID) | Sessão TMUX: $SESSION_NAME"

if [ "$RANDOM_PACA" -eq 1 ]; then
    echo "  PaCA Heterogêneo: ATIVADO (aleatório entre $PACA_MIN e $PACA_MAX)"
elif [ -n "$PACA_LIST" ]; then
    echo "  PaCA Heterogêneo: ATIVADO (lista: $PACA_LIST)"
else
    if [ "$ADAPTIVE_PACA" -eq 1 ]; then
        echo "  PaCA: $PACA (MÁXIMO) | PaCA Adaptativo (Server): ATIVADO"
    else
        echo "  PaCA: $PACA (fixo para todos)"
    fi
fi

if [ "$ADAPTIVE_RANK" -eq 1 ]; then
    echo "  Rank Adaptativo:    ATIVADO (min: $ADAPTIVE_RANK_MIN, max: $ADAPTIVE_RANK_MAX)"
fi

if [ -n "$SAVE_MODEL_FLAG" ]; then echo "  Salvar modelo: SIM ($SAVE_MODEL_PATH)"; fi
if [ -n "$LOAD_MODEL_FLAG" ]; then echo "  Carregar modelo: SIM ($LOAD_MODEL_PATH)"; fi
if [ "$DELTA_CODING" -eq 1 ]; then
    echo "  Compressão: LHDQ (Delta Coding ~1.67 bits/param)"
elif [ "$NO_QUANT" -eq 1 ]; then
    echo "  Compressão: DESATIVADA (float32 sem quantização)"
else
    echo "  Compressão: INT8 padrão (8 bits/param)"
fi
if [ "$ASTRA" -eq 1 ] || [ "$PARTITION_SOURCE" = "astra" ]; then
    echo "  ASTRA: enabled=$ASTRA | partição=$PARTITION_SOURCE (α=$DIRICHLET_ALPHA, seed=$PARTITION_SEED) | global-eval=$GLOBAL_EVAL | augment=$TRAIN_AUGMENT"
fi
echo "  Objetivo local: $LOCAL_OBJECTIVE | fake-quant=${FAKE_QUANT_BITS}bit, eval-quant=${EVAL_QUANT_BITS}bit ($FAKE_QUANT_LAYERS) | QAD beta=$QAD_BETA CE=$QAD_CE_WEIGHT T=$QAD_TEMPERATURE mu=$QAD_MU | bin-distance=$BIN_DISTANCE_STRENGTH"
if [ "$DRIFT" -eq 1 ] || [ "$DATASET" = "Cifar10_drift" ]; then
    echo "  Concept Drift: ATIVADO (Tipo: $DRIFT_TYPE | Round: $DRIFT_ROUND | Duração: $DRIFT_LENGTH | Clientes: $DRIFT_CLIENTS)"
fi
if [ -n "$LOCAL_EPOCHS" ]; then
    echo "  Épocas Locais (override): $LOCAL_EPOCHS"
fi
echo "===================================="

# ---- Preparação do Dataset ----
BALANCE_MODE="${BALANCE_PARAM:--}"

if [ "$PARTITION_SOURCE" = "astra" ]; then
    case "$DATASET" in
        Cifar10|Cifar10_drift|Cifar10_astra*)
            ASTRA_GEN_SCRIPT="../dataset/generate_Cifar10_astra_drift.py"
            NUM_CLASSES=10
            ;;
        Cifar100|Cifar100_drift|Cifar100_astra*)
            ASTRA_GEN_SCRIPT="../dataset/generate_Cifar100_astra_drift.py"
            NUM_CLASSES=100
            ;;
        *)
            echo "[ERRO] --partition-source astra suporta apenas CIFAR-10 ou CIFAR-100 (recebido: $DATASET)"
            exit 1
            ;;
    esac

    if [ -n "$DRIFT_TRANSFORM" ]; then
        EFF_DRIFT_TRANSFORM="$DRIFT_TRANSFORM"
    elif [ "$DRIFT" -eq 1 ]; then
        EFF_DRIFT_TRANSFORM="label_swap"
    else
        EFF_DRIFT_TRANSFORM="none"
    fi

    if [ "$DRIFT" -eq 0 ] && [ "$EFF_DRIFT_TRANSFORM" != "none" ]; then
        echo "[AVISO] --drift-transform $EFF_DRIFT_TRANSFORM informado sem --drift; treino permanecerá em phase1."
    fi

    if [ "$EFF_DRIFT_TRANSFORM" = "none" ]; then
        EFF_DRIFT_CLIENTS="none"
    else
        EFF_DRIFT_CLIENTS="$DRIFT_CLIENTS"
    fi

    ASTRA_GEN_ARGS=(
        --num-clients "$MAX_CLIENTS"
        --dirichlet-alpha "$DIRICHLET_ALPHA"
        --partition-seed "$PARTITION_SEED"
        --drift-transform "$EFF_DRIFT_TRANSFORM"
        --drift-clients "$EFF_DRIFT_CLIENTS"
        --drift-seed "$DRIFT_SEED"
        --noise-std "$NOISE_STD"
    )
    if [[ "$DATASET" == Cifar10_astra* ]] || [[ "$DATASET" == Cifar100_astra* ]]; then
        ASTRA_GEN_ARGS+=(--output-dir "$DATASET")
    else
        if ! DATASET=$(uv run "$ASTRA_GEN_SCRIPT" "${ASTRA_GEN_ARGS[@]}" --print-name); then
            echo "[ERRO] Falha ao resolver o nome do dataset ASTRA. Abortando antes de iniciar servidor/clientes."
            exit 1
        fi
    fi

    IN_FEATURES=3
    DIM=1600
    export PUMA_STRICT_PHASE=1

    SKIP_ARG=""
    if [ "$REGENERATE_DATA" -eq 0 ]; then
        SKIP_ARG="--skip-if-exists"
    fi
    echo "[INFO] Partição ASTRA-FL: dataset=$DATASET | classes=$NUM_CLASSES | alpha=$DIRICHLET_ALPHA | p_seed=$PARTITION_SEED | transform=$EFF_DRIFT_TRANSFORM | clients=$EFF_DRIFT_CLIENTS"
    if ! uv run "$ASTRA_GEN_SCRIPT" "${ASTRA_GEN_ARGS[@]}" $SKIP_ARG; then
        echo "[ERRO] Falha ao gerar/validar o dataset ASTRA. Abortando."
        exit 1
    fi
elif [ "$DRIFT" -eq 1 ] || [ "$DATASET" = "Cifar10_drift" ] || [ "$DATASET" = "Cifar100_drift" ]; then
    if [ "$DATASET" = "Cifar100" ] || [ "$DATASET" = "Cifar100_drift" ]; then
        DATASET="Cifar100_drift"
        GENERATOR_SCRIPT="../dataset/generate_Cifar100_drift.py"
        NUM_CLASSES=100
    else
        DATASET="Cifar10_drift"
        GENERATOR_SCRIPT="../dataset/generate_Cifar10_drift.py"
        NUM_CLASSES=10
    fi
    DRIFT=1
    if [ -n "$DRIFT_TRANSFORM" ]; then
        DATASET_DRIFT_TYPE="$DRIFT_TRANSFORM"
    else
        DATASET_DRIFT_TYPE="$DRIFT_TYPE"
        if [ "$DATASET_DRIFT_TYPE" = "abrupt" ] || [ "$DATASET_DRIFT_TYPE" = "gradual" ]; then
            DATASET_DRIFT_TYPE="label_swap"
        fi
    fi
    echo "[INFO] Dataset de Concept Drift ativado: $DATASET ($DRIFT_TYPE, transform: $DATASET_DRIFT_TYPE, clientes afetados: $DRIFT_CLIENTS, balance: $BALANCE_MODE)..."
    uv run "$GENERATOR_SCRIPT" noniid "$BALANCE_MODE" dir "$MAX_CLIENTS" --drift-type "$DATASET_DRIFT_TYPE" --drift-clients "$DRIFT_CLIENTS"
else
    # Busca o script no diretório dataset
    SCRIPT_PATH=$(find ../dataset -maxdepth 1 -iname "generate_${DATASET}.py" -print -quit)
    if [ -n "$SCRIPT_PATH" ]; then
        uv run "$SCRIPT_PATH" noniid "$BALANCE_MODE" dir "$MAX_CLIENTS"
    else
        echo "[ERRO] Dataset não reconhecido ou script de geração não encontrado para: $DATASET"
        exit 1
    fi
fi

if [ -n "$SAVE_MODEL_FLAG" ]; then
    mkdir -p "$WEIGHTS_DIR"
fi

# ---- Nome do Experimento ----
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
if [ -n "$EXP_NAME_OVERRIDE" ]; then
    EXP_NAME="$EXP_NAME_OVERRIDE"
else
    if [ "$ADAPTIVE_PACA" -eq 1 ] && [ "$ADAPTIVE_RANK" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_adaptpaca_adaptrank"
    elif [ "$ADAPTIVE_PACA" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_adaptpaca"
    elif [ "$ADAPTIVE_RANK" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_adaptrank"
    elif [ "$RANDOM_PACA" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_randompaca"
    elif [ -n "$PACA_LIST" ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_pacalist"
    else
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_paca${PACA}"
    fi
    # Sufixo ASTRA
    if [ "$ASTRA" -eq 1 ]; then
        EXP_NAME="${EXP_NAME}_astra"
    fi
    # Sufixo de compressão LHDQ
    if [ "$DELTA_CODING" -eq 1 ]; then
        EXP_NAME="${EXP_NAME}_deltacoding"
    fi
    # Sufixo de Concept Drift
    if [ "$DRIFT" -eq 1 ]; then
        EXP_NAME="${EXP_NAME}_drift_${DRIFT_TYPE}_r${DRIFT_ROUND}"
    fi
fi
echo "[INFO] Diretório de Resultados: ../results/$EXP_NAME"

# ---- Loop de Simulações ----
END_RUN=$((START_RUN + SIMULATIONS - 1))
for RUN in $(seq $START_RUN $END_RUN); do
    echo "========================================================="
    echo "[INFO] INICIANDO SIMULAÇÃO $RUN DE $SIMULATIONS"
    echo "========================================================="

    # Limpeza de segurança de processos e portas de simulações anteriores
    fuser -k "${PORT}/tcp" 2>/dev/null || true
    pkill -9 -f "(python|uv).*[s]erver.py" 2>/dev/null || true
    pkill -9 -f "(python|uv).*[c]lient.py" 2>/dev/null || true
    sleep 3

    # PaCA do servidor: se heterogêneo, usar o máximo
    if [ "$RANDOM_PACA" -eq 1 ]; then
        SERVER_PACA=$PACA_MAX
    elif [ -n "$PACA_LIST" ]; then
        SERVER_PACA=$(echo "$PACA_LIST" | tr ',' '\n' | sort -rn | head -1)
    else
        SERVER_PACA=$PACA
    fi

    # Diretório de logs
    LOG_DIR="../results/$EXP_NAME/logs/sim_$RUN"
    mkdir -p "$LOG_DIR"

    # Seed determinística por simulação para amostragem reprodutível de clientes
    RUN_SEED=$((SEED + (RUN - 1) * 1000))

    STRICT_ENV=""
    if [ "$PARTITION_SOURCE" = "astra" ]; then
        STRICT_ENV="PUMA_STRICT_PHASE=1 "
    fi

    # Comando do servidor
    SERVER_CMD="${STRICT_ENV}OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$DEVICE_ID uv run server.py \
        --host $HOST \
        --port $PORT \
        --clients-per-round $CLIENT_COUNT \
        --rounds $ROUNDS \
        --dataset $DATASET \
        --test-client-idx $TEST_CLIENT_IDX \
        --in-features $IN_FEATURES \
        --num-classes $NUM_CLASSES \
        --dim $DIM \
        --batch-size $BATCH_SIZE \
        --max-clients $MAX_CLIENTS \
        --seed $RUN_SEED \
        --prune $PRUNE \
        --device $DEVICE \
        -did $DEVICE_ID \
        --model $MODEL \
        --strategy $STRATEGY \
        --rank $RANK \
        --paca $SERVER_PACA \
        --config \"$CONFIG_FILE\" \
        --prune-freq $PRUNE_FREQ \
        $SAVE_MODEL_FLAG \
        $LOAD_MODEL_FLAG \
        --run-id $RUN \
        --exp-name $EXP_NAME \
        --timestamp $TIMESTAMP"
    SERVER_CMD="$SERVER_CMD --local-objective $LOCAL_OBJECTIVE --fake-quant-bits $FAKE_QUANT_BITS --eval-quant-bits $EVAL_QUANT_BITS --fake-quant-layers $FAKE_QUANT_LAYERS --qad-beta $QAD_BETA --qad-temperature $QAD_TEMPERATURE --qad-ce-weight $QAD_CE_WEIGHT --qad-mu $QAD_MU --bin-distance-strength $BIN_DISTANCE_STRENGTH"
    if [ "$ADAPTIVE_PACA" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --adaptive-paca"
        if [ -n "$ADAPTIVE_PACA_MIN" ]; then
            SERVER_CMD="$SERVER_CMD --adaptive-paca-min $ADAPTIVE_PACA_MIN"
        fi
        if [ -n "$ADAPTIVE_PACA_COOLDOWN" ]; then
            SERVER_CMD="$SERVER_CMD --adaptive-paca-cooldown $ADAPTIVE_PACA_COOLDOWN"
        fi
    fi
    if [ -n "$ANNEALING_RATIO" ]; then
        SERVER_CMD="$SERVER_CMD --annealing-ratio $ANNEALING_RATIO"
    fi
    if [ "$ADAPTIVE_RANK" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --adaptive-rank --adaptive-rank-min $ADAPTIVE_RANK_MIN --adaptive-rank-max $ADAPTIVE_RANK_MAX"
    fi
    if [ "${ALLOW_RANK_UPSCALE:-0}" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --allow-rank-upscale"
    fi
    if [ "$SORA_PRUNE" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --sora-prune"
    fi
    if [ "$DELTA_CODING" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --delta-coding"
    fi
    if [ "$DRIFT" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --drift --drift-type $DRIFT_TYPE --drift-round $DRIFT_ROUND --drift-length $DRIFT_LENGTH --drift-clients $DRIFT_CLIENTS --drift-freq $DRIFT_FREQ"
    fi
    if [ "$ASTRA" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --astra --astra-mu $ASTRA_MU --astra-alpha $ASTRA_ALPHA --astra-temperature $ASTRA_TEMPERATURE --astra-boot-rounds $ASTRA_BOOT_ROUNDS --astra-interval $ASTRA_INTERVAL --astra-local-epochs $ASTRA_LOCAL_EPOCHS"
    fi
    SERVER_CMD="$SERVER_CMD --global-eval $GLOBAL_EVAL"
    if [ "$DETERMINISTIC_SELECTION" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --deterministic-selection"
    fi
    if [ "$BLEND_GRADUAL_EVAL" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --blend-gradual-eval"
    fi
    if [ "$NO_QUANT" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --no-quant"
    fi
    SERVER_CMD="$SERVER_CMD 2>&1 | tee $LOG_DIR/server.log"

    # Encerra qualquer sessão anterior com o mesmo nome para evitar conflitos ('duplicate session')
    tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true
    sleep 1

    if [ "$AUTO_NEXT" -eq 1 ]; then
        tmux new-session -d -s "$SESSION_NAME" "$SERVER_CMD"
    else
        tmux new-session -d -s "$SESSION_NAME" "$SERVER_CMD ; echo 'Pressione ENTER nesta tela do servidor para fechar a sessão do tmux...'; read; tmux kill-session -t $SESSION_NAME"
    fi
    sleep 2

    # Lançar clientes
    for i in $(seq 0 $((MAX_CLIENTS-1))); do
        # Flags de PaCA para o cliente
        PACA_FLAGS="--paca $PACA"
        if [ "$RANDOM_PACA" -eq 1 ]; then
            PACA_FLAGS="--random-paca --paca-min $PACA_MIN --paca-max $PACA_MAX"
        elif [ -n "$PACA_LIST" ]; then
            PACA_FLAGS="--paca-list $PACA_LIST"
        fi

        # Flags de Otimização de Avaliação
        EVAL_FLAGS=""
        if [ "$SKIP_POST_EVAL" -eq 1 ]; then
            EVAL_FLAGS="$EVAL_FLAGS --skip-post-eval"
        fi
        if [ "$SKIP_TRAIN_EVAL" -eq 1 ]; then
            EVAL_FLAGS="$EVAL_FLAGS --skip-train-eval"
        fi

        # Flags de Concept Drift
        DRIFT_FLAGS=""
        if [ "$DRIFT" -eq 1 ]; then
            DRIFT_FLAGS="--drift --drift-type $DRIFT_TYPE --drift-round $DRIFT_ROUND --drift-length $DRIFT_LENGTH --drift-clients $DRIFT_CLIENTS --drift-freq $DRIFT_FREQ"
        fi

        # Distribuição round-robin de GPUs
        if [ "$CUSTOM_DID" -eq 1 ]; then
            CLIENT_DEVICE_ID=$DEVICE_ID
        elif [ "$NUM_GPUS" -gt 0 ]; then
            CLIENT_DEVICE_ID=$((i % NUM_GPUS))
        else
            CLIENT_DEVICE_ID="0"
        fi

        CLIENT_CMD="${STRICT_ENV}OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$CLIENT_DEVICE_ID uv run client.py \
            --client-idx $i \
            --host $HOST \
            --port $PORT \
            --dataset $DATASET \
            --rounds $ROUNDS \
            --batch-size $BATCH_SIZE \
            --grad-accum $GRAD_ACCUM \
            --ala $ALA \
            --device $DEVICE \
            --device_id $CLIENT_DEVICE_ID \
            --model $MODEL \
            --strategy $STRATEGY \
            --rank $RANK \
            $PACA_FLAGS \
            $EVAL_FLAGS \
            $DRIFT_FLAGS \
            --config \"$CONFIG_FILE\" \
            --num-classes $NUM_CLASSES \
            --in-features $IN_FEATURES \
            --run-id $RUN \
            --exp-name $EXP_NAME \
            --timestamp $TIMESTAMP"
        CLIENT_CMD="$CLIENT_CMD --local-objective $LOCAL_OBJECTIVE --fake-quant-bits $FAKE_QUANT_BITS --fake-quant-layers $FAKE_QUANT_LAYERS --qad-beta $QAD_BETA --qad-temperature $QAD_TEMPERATURE --qad-ce-weight $QAD_CE_WEIGHT --qad-mu $QAD_MU --bin-distance-strength $BIN_DISTANCE_STRENGTH"
        if [ "$DELTA_CODING" -eq 1 ]; then
            CLIENT_CMD="$CLIENT_CMD --delta-coding"
        fi
        if [ "$NO_QUANT" -eq 1 ]; then
            CLIENT_CMD="$CLIENT_CMD --no-quant"
        fi
        if [ "$TRAIN_AUGMENT" != "none" ]; then
            CLIENT_CMD="$CLIENT_CMD --train-augment $TRAIN_AUGMENT"
        fi
        if [ -n "$LEARNING_RATE" ]; then
            CLIENT_CMD="$CLIENT_CMD --learning-rate $LEARNING_RATE"
        fi
        if [ -n "$LOCAL_EPOCHS" ]; then
            CLIENT_CMD="$CLIENT_CMD --local-epochs $LOCAL_EPOCHS"
        fi
        if [ "$CLIENT_SEED" -eq 1 ] || [ "$PARTITION_SOURCE" = "astra" ]; then
            CLIENT_CMD="$CLIENT_CMD --seed $RUN_SEED"
        fi
        CLIENT_CMD="$CLIENT_CMD 2>&1 | tee $LOG_DIR/client_$i.log"
        if [ "$AUTO_NEXT" -eq 0 ]; then
            CLIENT_CMD="$CLIENT_CMD ; read"
        fi
        tmux new-window -t "$SESSION_NAME" -n "Client-$i" "$CLIENT_CMD"
    done

    echo "[INFO] Aguardando a simulação $RUN terminar em segundo plano..."
    while tmux has-session -t "$SESSION_NAME" 2>/dev/null; do
        sleep 5
    done

    echo "[INFO] Simulação $RUN concluída com sucesso!"
    sleep 2
done
