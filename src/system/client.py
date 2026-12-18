
import socket
import pickle
import struct
import copy
import time
import os
import sys
import argparse
import logging
import random
import gc
import psutil
from pathlib import Path

# Desativa checagem online redundante do Hugging Face Hub (usa cache local instantaneamente)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import h5py

from lora_clip.clip_setup import (
    load_config, resolve_run_modes, build_run_config, build_model
)

from lora_clip.clip_setup import build_optimizer
from lora_clip.sora import get_trainable_state_dict

# --- HACK PERMITIDO: Inserindo a pasta 'src' no path do Python ---
# Nota: Esta é uma mitigação aceita enquanto o projeto não for
# completamente empacotado como biblioteca via pyproject.toml
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.append(str(parent_dir))
# -----------------------------------------------------------------

from utils.data_utils import read_client_data, TransformedDataset
from utils.drift_schedule import DriftPhase, phase_for_round, resolve_drift_clients
from prunning import prune_and_restructure
from ALA import ALA
from ALA_LoRA import ALA_LoRA
from model import SimpleModel
from utils.network_utils import send_data, recv_data
from utils.fl_math import quantization, dequantization, evaluate_model, set_parameters
from utils.fl_math import (resize_model_to_pruned, fake_quantize_model_weights_,
                           restore_master_weights_, apply_bin_distance_gradients_)
from utils.lhdq import lhdq_encode, lhdq_decode, is_lhdq_encoded
from astra import astra_loss, qad_loss

# --- CONFIGURAÇÃO DE OBSERVABILIDADE (LOGGING ENXUTO) ---
logging.basicConfig(
    level=logging.DEBUG,
    format='%(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)
# --------------------------------------------------------

# --- MONITORAMENTO DE RAM (psutil) ---
def log_memory_usage(round_num, phase="", client_idx=0):
    """Loga o consumo de memória RAM (RSS) do processo atual.
    Chamado em pontos-chave do loop de rodadas para rastrear
    picos de memória durante o Concept Drift gradual."""
    process = psutil.Process(os.getpid())
    mem = process.memory_info()
    rss_mb = mem.rss / (1024 * 1024)
    vms_mb = mem.vms / (1024 * 1024)
    logger.info(f"[RAM] Client {client_idx} | Round {round_num} | {phase}: RSS={rss_mb:.1f} MB, VMS={vms_mb:.1f} MB")
    return rss_mb
# -------------------------------------

def map_sequential_to_simplemodel(state_dict):
    mapped_dict = {}
    mapping = {
        '0.weight': 'conv1.0.weight',
        '0.bias': 'conv1.0.bias',
        '3.weight': 'conv2.0.weight', 
        '3.bias': 'conv2.0.bias',
        '7.weight': 'fc1.0.weight',
        '7.bias': 'fc1.0.bias',
        '9.weight': 'fc.weight',
        '9.bias': 'fc.bias'
    }
    for sequential_key, simple_key in mapping.items():
        if sequential_key in state_dict:
            mapped_dict[simple_key] = state_dict[sequential_key]
    return mapped_dict

# def dequantization(global_state):
#     dequantized_state_dict = {}
#     for k, v in global_state.items():
#         if isinstance(v, dict) and v.get('dtype') == 'quantized_int8':
#             scale = v['scale']
#             dequantized_state_dict[k] = v['weights'].float() * scale
#         else:
#             dequantized_state_dict[k] = v
#     return dequantized_state_dict

# def quantization(state_dict):
#     quantized_state_dict = {}
#     for k, v in state_dict.items():
#         if isinstance(v, torch.Tensor):
#             scale = torch.max(torch.abs(v)) / 127.0
#             quantized_weights = torch.clamp((v / scale).round(), -128, 127).to(torch.int8)
#             quantized_state_dict[k] = {
#                 'dtype': 'quantized_int8',
#                 'scale': scale,
#                 'weights': quantized_weights
#             }
#         else:
#             quantized_state_dict[k] = v
#     return quantized_state_dict

def local_training(model, state_dict, prune, train_loader, test_loader, learning_rate=0.01, round_num=2, alaarg=1, ala=None, model_type='cnn', run_config=None, grad_accum=None, astra_config=None, local_epochs=None,
                   local_objective='astra', fake_quant_bits=0, qad_beta=1.0,
                   qad_temperature=1.0, qad_ce_weight=0.0,
                   bin_distance_strength=0.0, fake_quant_layers='all', qad_mu=0.0):
    # Verifica se os pesos precisam ser desquantizados (se não forem tensores)
    if state_dict and not isinstance(next(iter(state_dict.values())), torch.Tensor):
        state_dict = dequantization(state_dict)

    astra_enabled = bool(astra_config and astra_config.get('enabled'))
    if astra_enabled and model_type not in ('cnn', 'clip', 'slm'):
        raise ValueError('ASTRA local training currently supports CNN/CLIP/SLM only')
    
    personalized_acc = None  # Inicializa a variável que guardará a acurácia pós-ALA
    
    if round_num >= 2 and prune == 1:
        if model_type == 'cnn':
            state_dict = map_sequential_to_simplemodel(state_dict)
    # === CORREÇÃO ESTRUTURAL PARA CLIP E SLM ===
    if model_type in ['clip', 'slm']:
        # FedALA_LoRA só se aplica a CLIP (model_type != 'slm').
        # Evita deepcopy desnecessário do SLM inteiro (~4-6 GB).
        needs_ala = (alaarg == 0 and round_num >= 2 and model_type != 'slm' and not astra_enabled)
        
        if needs_ala:
            global_model = copy.deepcopy(model)
            global_model = resize_model_to_pruned(global_model, state_dict)
            logger.info(f"Client {ala.cid}: Applying FedALA_LoRA (Adaptive Local Aggregation)...")
            local_initialization(ala, global_model, model)
            personalized_acc, _ = evaluate_model(model, test_loader)
            logger.info(f"Client {ala.cid}: Post-ALA Test Accuracy: {personalized_acc:.2f}%")
            del global_model
        else:
            resize_model_to_pruned(model, state_dict)
        
    else:
        # --- LÓGICA ANTIGA PARA CNN MANTIDA INTACTA ---
        local_model = resize_model_to_pruned(model, state_dict)
        if alaarg == 0 and not astra_enabled:
            state = copy.deepcopy(local_model)
            if round_num >= 2:
                logger.info(f"Client {ala.cid}: Applying FedALA (Adaptive Local Aggregation)...")
                local_initialization(ala, state, model)
                set_parameters(model, state)
                personalized_acc, _ = evaluate_model(model, test_loader)
                logger.info(f"Client {ala.cid}: Post-ALA Test Accuracy: {personalized_acc:.2f}%")
            del state
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    device = next(model.parameters()).device

    # ASTRA starts the student from the received global state. FedALA's
    # personalized initialization would change the reference in Eq. 2.
    # QAD also needs the frozen round-global teacher (and reference for proximal)
    # even in the standard (non-ASTRA) scenario.
    reference_params = None
    teacher = None
    needs_reference = astra_enabled or (local_objective == 'qad')
    if needs_reference:
        reference_params = {name: p.detach().clone() for name, p in model.named_parameters()
                            if p.requires_grad}
        needs_teacher = (local_objective == 'qad' or
                         (astra_enabled and local_objective == 'astra'
                          and astra_config and astra_config.get('alpha', 0) > 0))
        if needs_teacher:
            teacher = copy.deepcopy(model).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
    
    # --- 1. SELEÇÃO DE OTIMIZADOR ---
    if model_type in ['clip', 'slm']:
        if model_type == 'clip':
            from lora_clip.clip_setup import build_optimizer, train_epoch, update_paca_runtime
        else:
            from lora_slm.slm_setup import build_optimizer, train_epoch, update_paca_runtime
        
        # --- PaCA RUNTIME UPDATE ---
        paca_config = run_config["model"].get("paca", {})
        if paca_config.get("enabled"):
            update_paca_runtime(model, paca_config.get("upper_layers"))
        
        # --- DIAGNÓSTICO: Contagem de parâmetros treináveis (após PaCA update) ---
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if not hasattr(model, '_last_trainable_count') or model._last_trainable_count != trainable_count:
            logger.info(f"[DIAG] Parâmetros treináveis neste round: {trainable_count:,}")
            model._last_trainable_count = trainable_count
            
        # VRAM OPTIMIZATION: Habilita Gradient Checkpointing para SLM (Ação 1)
        if model_type == 'slm':
            if hasattr(model, "slm_model") and hasattr(model.slm_model, "gradient_checkpointing_enable"):
                model.slm_model.gradient_checkpointing_enable()
                # logger.debug("Gradient Checkpointing ativado no SLM (Redução de VRAM).")
        
        optimizer, sparse_optimizer = build_optimizer(model, run_config)
        is_sora = run_config["model"]["lora"]["mode"] in ["with_sora_no_schedule", "with_sora_schedule"]
        sparse_lambda = run_config["model"].get("sora", {}).get("sparse_lambda", 0.0) if is_sora else 0.0
        
        # Prioridade: --local-epochs (CLI) > curriculum ASTRA > config do modelo.
        if local_epochs is not None:
            eff_local_epochs = local_epochs
        elif astra_enabled and astra_config is not None:
            eff_local_epochs = astra_config.get('local_epochs',
                                                run_config.get("training", {}).get("epochs", 1) if run_config else 1)
        else:
            eff_local_epochs = run_config.get("training", {}).get("epochs", 1) if run_config else 1
        accumulation_steps = grad_accum if grad_accum is not None else (run_config.get("training", {}).get("gradient_accumulation_steps", 4) if run_config else 4)
        for ep in range(eff_local_epochs):
            metrics = train_epoch(model, train_loader, optimizer, sparse_optimizer, sparse_lambda, accumulation_steps=accumulation_steps,
                                 astra_reference=reference_params if (astra_enabled or local_objective == 'qad') else None,
                                 astra_teacher=teacher if (astra_enabled or local_objective == 'qad') else None,
                                 astra_mu=(astra_config or {}).get('mu', qad_mu),
                                 astra_alpha=astra_config.get('alpha', 0.0) if astra_enabled and astra_config else 0.0,
                                 astra_temperature=astra_config.get('temperature', 3.0) if astra_enabled and astra_config else 3.0,
                                 local_objective=local_objective,
                                 fake_quant_bits=fake_quant_bits,
                                 fake_quant_layers=fake_quant_layers,
                                 qad_beta=qad_beta,
                                 qad_temperature=qad_temperature,
                                 qad_ce_weight=qad_ce_weight,
                                 bin_distance_strength=bin_distance_strength)
            logger.info(f"Local Epoch {ep+1}/{eff_local_epochs} - CE Loss: {metrics['ce_loss']:.4f} | Sparse Loss: {metrics['sparse_loss']:.4f}")
    else:
        # --- DIAGNÓSTICO: Contagem de parâmetros treináveis ---
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if not hasattr(model, '_last_trainable_count') or model._last_trainable_count != trainable_count:
            logger.info(f"[DIAG] Parâmetros treináveis neste round: {trainable_count:,}")
            model._last_trainable_count = trainable_count
        
        optimizer = optim.SGD(model.parameters(), lr=learning_rate)
        sparse_optimizer = None

        model_dtype = next(model.parameters()).dtype
        
        epochs = astra_config['local_epochs'] if astra_enabled else (local_epochs if local_epochs is not None else 1)
        for _ in range(epochs):
            for x, y in train_loader:
                if x.is_floating_point():
                    x = x.to(device, dtype=model_dtype)
                else:
                    x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad()
                teacher_logits = None
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(x)
                        if isinstance(teacher_logits, dict):
                            teacher_logits = teacher_logits['logits']

                master_backups = {}
                if fake_quant_bits:
                    master_backups = fake_quantize_model_weights_(
                        model, fake_quant_bits, fake_quant_layers)
                output = model(x)
                if isinstance(output, dict):
                    output = output["logits"]

                if local_objective == 'qad':
                    mu = (astra_config or {}).get('mu', qad_mu)
                    loss = qad_loss(
                        output, teacher_logits, model, reference_params,
                        mu, beta=qad_beta,
                        temperature=qad_temperature, labels=y,
                        ce_weight=qad_ce_weight)
                elif astra_enabled and local_objective == 'astra':
                    loss = astra_loss(output, y, model, reference_params,
                                      astra_config['mu'], astra_config['alpha'],
                                      astra_config['temperature'], teacher_logits)
                else:
                    loss = loss_fn(output, y)
                loss.backward()
                if master_backups:
                    restore_master_weights_(model, master_backups)
                if bin_distance_strength:
                    apply_bin_distance_gradients_(
                        model, fake_quant_bits, bin_distance_strength,
                        fake_quant_layers)
                optimizer.step()

    del teacher, reference_params
    
    # --- 2. SELEÇÃO DOS PESOS QUE SERÃO ENVIADOS PARA O SERVIDOR ---
    if model_type in ['clip', 'slm']:
        if model_type == 'clip':
            from lora_clip.sora import get_trainable_state_dict
        else:
            from lora_slm.sora import get_trainable_state_dict
        return get_trainable_state_dict(model), personalized_acc 
    else:
        return model.state_dict(), personalized_acc 



import torchvision.transforms as T
from PIL import Image

def get_clip_transform():
    class ClipTransform:
        def __init__(self):
            import torchvision.transforms as T
            self.resize = T.Resize((224, 224), antialias=True)
            self.normalize = T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])

        def __call__(self, img_tensor):
            if img_tensor.shape[-2:] != (224, 224):
                img_tensor = self.resize(img_tensor)
            if not img_tensor.is_floating_point():
                img_tensor = img_tensor.float() / 255.0
            elif img_tensor.max() > 1.0:
                img_tensor = img_tensor / 255.0
            if img_tensor.min() >= 0.0:
                img_tensor = self.normalize(img_tensor)
            return img_tensor

    return ClipTransform()


def get_astra_train_transform():
    """Augmentation de treino do ASTRA-FL (RandomCrop 32 pad 4 + HorizontalFlip) sobre tensores em [-1, 1]."""
    return T.Compose([
        T.RandomCrop(32, padding=4, fill=-1.0),
        T.RandomHorizontalFlip(),
    ])


def load_data(dataset, client_idx, device, is_train=True, batch_size=8, is_clip=False, is_slm=False, slm_config=None, phase=None, train_augment='none'):
    res = read_client_data(dataset, client_idx, is_train, phase=phase)
    if isinstance(res, tuple):
        X, y = res
    else:
        X, y = zip(*res)
        X = torch.stack(X)
        y = torch.tensor(y, dtype=torch.long)
    
    if is_slm:
        from lora_slm.slm_setup import CustomCollator
        from transformers import AutoProcessor
        
        processor = AutoProcessor.from_pretrained(slm_config["model"]["name"])
        label_to_idx = {i: i for i in range(1000)}
        label_to_idx.update({str(i): i for i in range(1000)})
        collate_fn = CustomCollator(processor, label_to_idx)
        
        slm_data = []
        for x_tensor, y_tensor in zip(X, y):
            x_tensor = x_tensor.cpu().float()
            
            # Se o tensor vier com normalização do CLIP (valores negativos < -0.1)
            if x_tensor.min() < -0.1:
                clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(-1, 1, 1)
                clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(-1, 1, 1)
                if x_tensor.shape[0] == 3:
                    x_tensor = x_tensor * clip_std + clip_mean
                else:
                    x_tensor = x_tensor * 0.5 + 0.5
            elif x_tensor.min() < 0:
                # Normalização padrão [-1, 1]
                x_tensor = x_tensor * 0.5 + 0.5
                
            if x_tensor.max() <= 1.0:
                x_tensor = x_tensor * 255.0
                
            # Clamp to [0, 255] range
            x_tensor = torch.clamp(x_tensor, 0, 255)
            x_numpy = x_tensor.byte().numpy()
            
            if x_numpy.shape[0] in [1, 3]: # (C, H, W) -> (H, W, C)
                x_numpy = np.transpose(x_numpy, (1, 2, 0))
            if x_numpy.shape[-1] == 1:
                x_numpy = np.squeeze(x_numpy, axis=-1)
                
            pil_img = Image.fromarray(x_numpy)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            
            slm_data.append({"image": pil_img, "label": y_tensor.item()})
            
        pin_mem = True if hasattr(device, 'type') and device.type == 'cuda' else False
        return DataLoader(slm_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=pin_mem)

    # Transformação sob demanda por mini-batch (evita expansão de 6GB de RAM CPU para CLIP)
    if is_clip:
        transform = get_clip_transform()
    elif is_train and train_augment == 'astra' and not is_slm:
        transform = get_astra_train_transform()
    else:
        transform = None
    dataset_obj = TransformedDataset(X, y, transform=transform)
    loader = DataLoader(dataset_obj, batch_size=batch_size, shuffle=True)
    gc.collect()
    return loader


def load_blended_data(dataset, client_idx, device, alpha, is_train=True, batch_size=8, is_clip=False, is_slm=False, slm_config=None, phase1_tensors=None, phase2_tensors=None, train_augment='none'):
    """Carrega dados interpolando proporcionalmente Phase 1 e Phase 2 (Gradual Drift)."""
    if phase1_tensors is not None and phase2_tensors is not None:
        X1, y1 = phase1_tensors
        X2, y2 = phase2_tensors
    else:
        res1 = read_client_data(dataset, client_idx, is_train, phase="phase1")
        res2 = read_client_data(dataset, client_idx, is_train, phase="phase2")

        if isinstance(res1, tuple):
            X1, y1 = res1
        else:
            X1, y1 = zip(*res1)
            X1 = torch.stack(X1)
            y1 = torch.tensor(y1, dtype=torch.long)

        if isinstance(res2, tuple):
            X2, y2 = res2
        else:
            X2, y2 = zip(*res2)
            X2 = torch.stack(X2)
            y2 = torch.tensor(y2, dtype=torch.long)

    n_total = len(X1)
    n2 = int(round(alpha * n_total))
    n1 = n_total - n2

    if n1 > 0:
        idx1 = torch.randperm(len(X1))[:n1]
        sub_X1, sub_y1 = X1[idx1], y1[idx1]
    else:
        sub_X1, sub_y1 = torch.empty((0, *X1.shape[1:]), dtype=X1.dtype, device=X1.device), torch.empty((0,), dtype=y1.dtype, device=y1.device)

    if n2 > 0:
        if n2 > len(X2):
            logger.warning(f"[DRIFT GRADUAL] Cliente {client_idx}: phase2 tem {len(X2)} amostras (< n2={n2}); usando {len(X2)}")
        idx2 = torch.randperm(len(X2))[:n2]
        sub_X2, sub_y2 = X2[idx2], y2[idx2]
    else:
        sub_X2, sub_y2 = torch.empty((0, *X2.shape[1:]), dtype=X2.dtype, device=X2.device), torch.empty((0,), dtype=y2.dtype, device=y2.device)

    X = torch.cat([sub_X1, sub_X2], dim=0)
    y = torch.cat([sub_y1, sub_y2], dim=0)

    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]

    del sub_X1, sub_y1, sub_X2, sub_y2
    if phase1_tensors is None:
        del X1, y1, X2, y2
    gc.collect()

    if is_clip:
        transform = get_clip_transform()
    elif is_train and train_augment == 'astra' and not is_slm:
        transform = get_astra_train_transform()
    else:
        transform = None
    dataset_obj = TransformedDataset(X, y, transform=transform)
    loader = DataLoader(dataset_obj, batch_size=batch_size, shuffle=True)
    gc.collect()
    return loader


def save_results(args, rs_global_acc, rs_global_loss, rs_ala_acc, rs_local_acc, rs_train_acc, idx=0, argalgo=0, rs_post_p2p_acc=None, rs_post_p2p_encounter_ids=None, rs_p2p_data_sent_mb=None, rs_p2p_data_sent_enc_ids=None, rs_ram_rss=None, rs_ota_encounter_epochs=None, rs_ota_mean_distances=None, rs_ota_is_aggregator=None):
    b = "FedALA" if argalgo == 0 else "FedAVG"
    
    paca_val = args.paca if (isinstance(args.paca, (int, float)) and not isinstance(args.paca, bool) and args.paca > 0) else 0
    rank_val = args.rank if (isinstance(args.rank, (int, float)) and not isinstance(args.rank, bool) and args.rank > 0) else 8
    ts_suffix = f"_{args.timestamp}" if hasattr(args, 'timestamp') and args.timestamp else ""
    algo = f"client_{idx}_{args.dataset}_{args.strategy}_rank{rank_val}_paca{paca_val}_{b}_run{args.run_id}{ts_suffix}"
    
    current_dir = Path(__file__).resolve().parent
    result_path = current_dir.parent / "results" / args.exp_name
    result_path.mkdir(parents=True, exist_ok=True)
    
    file_path = result_path / f"{algo}.h5"
    logger.info(f"Salvando resultados em: {file_path}")
    
    with h5py.File(file_path, 'w') as hf:
        hf.create_dataset('rs_global_acc', data=rs_global_acc)
        hf.create_dataset('rs_global_loss', data=rs_global_loss)
        if rs_ala_acc is not None and len(rs_ala_acc) > 0:
            hf.create_dataset('rs_ala_acc', data=rs_ala_acc)
        hf.create_dataset('rs_local_acc', data=rs_local_acc)
        hf.create_dataset('rs_train_acc', data=rs_train_acc)
        if rs_post_p2p_acc is not None and len(rs_post_p2p_acc) > 0:
            hf.create_dataset('rs_post_p2p_acc', data=rs_post_p2p_acc)
        if rs_post_p2p_encounter_ids is not None and len(rs_post_p2p_encounter_ids) > 0:
            hf.create_dataset('rs_post_p2p_encounter_ids', data=rs_post_p2p_encounter_ids)
        if rs_p2p_data_sent_mb is not None and len(rs_p2p_data_sent_mb) > 0:
            hf.create_dataset('rs_p2p_data_sent_mb', data=rs_p2p_data_sent_mb)
        if rs_p2p_data_sent_enc_ids is not None and len(rs_p2p_data_sent_enc_ids) > 0:
            hf.create_dataset('rs_p2p_data_sent_enc_ids', data=rs_p2p_data_sent_enc_ids)
        # Métricas OTA (Fase 3): distância, época do encontro, papel do cliente
        if rs_ota_encounter_epochs is not None and len(rs_ota_encounter_epochs) > 0:
            hf.create_dataset('rs_ota_encounter_epochs', data=rs_ota_encounter_epochs)
        if rs_ota_mean_distances is not None and len(rs_ota_mean_distances) > 0:
            hf.create_dataset('rs_ota_mean_distances', data=rs_ota_mean_distances)
        if rs_ota_is_aggregator is not None and len(rs_ota_is_aggregator) > 0:
            hf.create_dataset('rs_ota_is_aggregator', data=rs_ota_is_aggregator)
        hf.attrs['paca_used'] = paca_val
        if rs_ram_rss is not None and len(rs_ram_rss) > 0:
            hf.create_dataset('rs_ram_rss_mb', data=rs_ram_rss)
        if getattr(args, 'drift', False):
            hf.attrs['drift_enabled'] = True
            hf.attrs['drift_type'] = getattr(args, 'drift_type', 'abrupt')
            hf.attrs['drift_round'] = getattr(args, 'drift_round', 10)
            hf.attrs['drift_length'] = getattr(args, 'drift_length', 5)
            hf.attrs['drift_clients'] = getattr(args, 'drift_clients', '0')

def local_initialization(ala, received_global_model, model, mask=None):
    ala.adaptive_local_aggregation(received_global_model, model, mask=mask)

# def resize_model_to_pruned(model, pruned_dict):
#     """ Redimensiona o modelo existente para as dimensões podadas """
#     with torch.no_grad():
#         for name, param in model.named_parameters():
#             if name in pruned_dict:
#                 pruned_weight = pruned_dict[name]
                
#                 if param.shape != pruned_weight.shape:
#                     logger.debug(f"Redimensionando {name}: {param.shape} -> {pruned_weight.shape}")
#                     new_param = nn.Parameter(pruned_weight.to(param.device))
                    
#                     if '.' in name:
#                         parts = name.split('.')
#                         module = model
#                         for part in parts[:-1]:
#                             module = getattr(module, part)
#                         setattr(module, parts[-1], new_param)
#                         if hasattr(module, 'r') and 'lora_A' in name:
#                             module.r = pruned_weight.shape[0]
#                     else:
#                         setattr(model, name, new_param)
#                 else:
#                     param.data.copy_(pruned_weight.to(param.device))
#     return model

def parse_args():
    # Colocar um argumento -t para servir como um for 
    parser = argparse.ArgumentParser(description='Federated Learning Client')
    parser.add_argument('--host', type=str, default='localhost')
    parser.add_argument('--port', type=int, default=9000)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--dataset', type=str, default='Cifar100')
    parser.add_argument('--client-idx', type=int, default=0)
    parser.add_argument('--in-features', type=int, default=3)
    parser.add_argument('--num-classes', type=int, default=100)
    parser.add_argument('--dim', type=int, default=1600)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=4, help='Passos de Gradient Accumulation (default: 4)')
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--random-client', action='store_true')
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda", "mps"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument("--ala", type=int, default=0)
    parser.add_argument("--model", type=str, default="cnn")
    parser.add_argument('--config', type=str, default="lora_clip/train_config.yml")
    parser.add_argument('--experiments', type=int, default=1)
    parser.add_argument('--run-id', type=int, default=1)
    parser.add_argument('--exp-name', type=str, default='default_exp', help='Nome da sessão')
    parser.add_argument('--timestamp', type=str, default='', help='Timestamp para diferenciar rodadas de simulação')
    parser.add_argument('--strategy', type=str, default='lora', choices=['lora', 'adalora', 'sora_with_schedule', 'sora_no_schedule'])
    parser.add_argument('--rank', type=int, default=8, help='Rank para o SoRA/LoRA') 
    parser.add_argument('--paca', type=int, default=12, help='Número de camadas para a estratégia PaCA')
    
    # --- Parâmetros de Sparsidade (SoRA) ---
    parser.add_argument('--sparse-lr', type=float, default=None, help='Taxa de aprendizado para a poda (Softshrink)')
    parser.add_argument('--max-lambda', type=float, default=None, help='Força máxima da penalidade L1 (max_lambda)')
    
    # --- PaCA Heterogêneo ---
    parser.add_argument('--random-paca', action='store_true', help='Sorteia um valor de PaCA aleatório para este cliente')
    parser.add_argument('--paca-min', type=int, default=1, help='Valor mínimo de PaCA no sorteio aleatório')
    parser.add_argument('--paca-max', type=int, default=12, help='Valor máximo de PaCA no sorteio aleatório')
    parser.add_argument('--paca-list', type=str, default=None, help='Lista de PaCAs pré-definidos por cliente (ex: "4,6,8,12"). O cliente usa o valor na posição client_idx %% len(lista)')
    parser.add_argument('--prune', type=int, default=1, choices=[0, 1], help='Estado recebido/legado de pruning (1=ativado, 0=desativado)')
    parser.add_argument('--mode', type=str, default='centralized', choices=['centralized', 'decentralized'])
    parser.add_argument('--max-epochs', type=int, default=0, help='Limite de epocas no modo descentralizado (0 = infinito)')
    parser.add_argument('--delta-coding', action='store_true', help='Ativa LHDQ (Low Huffman-coded Delta Quantization) em vez de int8')
    
    # --- Otimização de Avaliação ---
    parser.add_argument('--skip-post-eval', action='store_true', help='Pula todas as avaliações pós-treino no cliente (local_test_acc e train_acc) para máxima velocidade, mantendo apenas Global Model Test Acc')
    parser.add_argument('--skip-train-eval', action='store_true', help='Pula apenas a avaliação demorada no conjunto de treino pós-treino')
    
    # --- Concept Drift Simulation ---
    parser.add_argument('--drift', action='store_true', help='Ativa simulação de Concept Drift temporal')
    parser.add_argument('--drift-type', type=str, default='abrupt', choices=['abrupt', 'gradual'], help='Tipo de transição temporal (abrupt ou gradual)')
    parser.add_argument('--drift-round', type=int, default=10, help='Rodada de comunicação em que o drift ocorre (ou inicia o gradual)')
    parser.add_argument('--drift-length', type=int, default=5, help='Duração em rodadas da transição gradual')
    parser.add_argument('--drift-clients', type=str, default='0', help='IDs dos clientes que sofrem drift (ex: "0" ou "0,1")')
    parser.add_argument('--drift-freq', type=int, default=0, help='Frequência (em rodadas) de ocorrência de drift periódico (ex: 5 para drift a cada 5 rounds)')

    # --- ASTRA / Reprodutibilidade ---
    parser.add_argument('--train-augment', type=str, default='none', choices=['none', 'astra'], help='Data augmentation de treino (astra = RandomCrop32+HorizontalFlip)')
    parser.add_argument('--seed', type=int, default=None, help='Seed determinística opcional do cliente')
    parser.add_argument('--no-quant', action='store_true', help='Desativa quantização int8 no envio ao servidor')
    parser.add_argument('--local-epochs', type=int, default=None, help='Sobrescreve o número de épocas locais por rodada (ex: 1 para LoRA-CLIP/CNN)')
    parser.add_argument('--local-objective', choices=['ce', 'astra', 'qad'], default='astra',
                        help='Objetivo local CNN: CE, ASTRA legado ou QAD com teacher global congelado')
    parser.add_argument('--fake-quant-bits', type=int, default=0,
                        help='Bits da fake quantization no forward local (0 desativa)')
    parser.add_argument('--fake-quant-layers', choices=['all', 'hidden'], default='all',
                        help='Fake-quantiza todos os pesos ou preserva primeira/última camadas')
    parser.add_argument('--qad-beta', type=float, default=1.0, help='Peso do KL teacher||student no QAD')
    parser.add_argument('--qad-temperature', type=float, default=1.0, help='Temperatura do QAD')
    parser.add_argument('--qad-ce-weight', type=float, default=0.0,
                        help='Peso CE no QAD (0 = QAD puro; >0 = adaptação híbrida)')
    parser.add_argument('--qad-mu', type=float, default=0.0,
                        help='Proximal mu para QAD no modo sem ASTRA (0 desativa)')
    parser.add_argument('--bin-distance-strength', type=float, default=0.0,
                        help='Força da modulação QRPK-inspired dos gradientes')

    return parser.parse_args()

def main():
    args = parse_args()

    if args.local_objective == 'qad' and args.fake_quant_bits == 0:
        raise ValueError('--local-objective qad requires --fake-quant-bits >= 2')
    if args.bin_distance_strength and args.fake_quant_bits == 0:
        raise ValueError('--bin-distance-strength requires --fake-quant-bits >= 2')

    if args.seed is not None:
        client_seed = args.seed + args.client_idx
        random.seed(client_seed)
        np.random.seed(client_seed)
        torch.manual_seed(client_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(client_seed)
        logger.info(f"Seed determinística do cliente configurada: {client_seed}")
    
    # Configuração inteligente de device: MPS > CUDA > CPU
    if args.device == "mps":
        if torch.backends.mps.is_available():
            logger.info("Using Metal Performance Shaders (MPS) for MacBook GPU acceleration.")
        else:
            logger.warning("MPS is not available. Falling back to CUDA if available, otherwise CPU.")
            if torch.cuda.is_available():
                args.device = "cuda"
            else:
                args.device = "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available. Checking for MPS...")
            if torch.backends.mps.is_available():
                logger.info("Falling back to Metal Performance Shaders (MPS).")
                args.device = "mps"
            else:
                logger.warning("CUDA and MPS not available. Using CPU.")
                args.device = "cpu"
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    
    logger.info(f"Device set to: {args.device}")
    
    device = torch.device(args.device)
    
    # --- Resolução do PaCA Heterogêneo ---
    if args.paca_list is not None:
        # Modo lista: valores pré-definidos por cliente (determinístico)
        paca_values = [int(x.strip()) for x in args.paca_list.split(',')]
        args.paca = paca_values[args.client_idx % len(paca_values)]
        logger.info(f"PaCA Heterogêneo (lista): Cliente {args.client_idx} usando PaCA = {args.paca}")
    elif args.random_paca:
        # Modo aleatório: sorteia uma vez no início (seed baseada no client_idx + run_id para reprodutibilidade)
        rng = random.Random(args.client_idx * 1000 + args.run_id)
        args.paca = rng.randint(args.paca_min, args.paca_max)
        logger.info(f"PaCA Heterogêneo (aleatório): Cliente {args.client_idx} sorteou PaCA = {args.paca} (intervalo [{args.paca_min}, {args.paca_max}])")
    
    logger.info("=== Federated Learning Client ===")
    logger.info(f"Host: {args.host}:{args.port}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Client: {args.client_idx} | PaCA: {args.paca}")
    logger.info(f"Rounds: {args.rounds}")
    logger.info(f"Batch size: {args.batch_size} | LR: {args.learning_rate}")
    logger.info("=================================")
    
    run_config = None
    # Adoção de Structural Pattern Matching
    match args.model:
        case 'cnn':
            match args.dataset:
                case 'MNIST':
                    model = SimpleModel(in_features=1, num_classes=10, dim=1024)
                case ds if ds in ('Cifar10', 'Cifar10_drift') or ds.startswith('Cifar10_astra'):
                    model = SimpleModel(in_features=args.in_features, num_classes=10, dim=args.dim)
                case ds if ds in ('Cifar100', 'Cifar100_drift') or ds.startswith('Cifar100_astra'):
                    model = SimpleModel(in_features=args.in_features, num_classes=args.num_classes, dim=args.dim)
                case _:
                    logger.error(f"Dataset inválido: {args.dataset}")
                    sys.exit(1)
        case 'clip' | 'slm':
            if args.model == 'clip':
                config = load_config(args.config)
            else:
                from lora_slm.slm_setup import load_config as load_config_slm
                config = load_config_slm(args.config)
            
            if args.strategy == 'lora':
                config["model"]["lora"]["mode"] = "with_lora"
            elif args.strategy == 'adalora':
                config["model"]["lora"]["mode"] = "with_adalora"
            elif args.strategy == 'sora_with_schedule':
                config["model"]["lora"]["mode"] = "with_sora_schedule"
            elif args.strategy == 'sora_no_schedule':
                config["model"]["lora"]["mode"] = "with_sora_no_schedule"

                
            if "paca" not in config["model"]:
                config["model"]["paca"] = {}
                
            if "lora" in config["model"]:
                config["model"]["lora"]["r"] = args.rank
                
            if args.paca is not None and args.paca > 0:
                config["model"]["paca"]["enabled"] = True
                config["model"]["paca"]["upper_layers"] = args.paca
            else:
                config["model"]["paca"]["enabled"] = False
                config["model"]["paca"]["upper_layers"] = None
            
            if args.model == 'clip':
                run_mode = resolve_run_modes(config)[0]
                run_config = build_run_config(config, run_mode=run_mode)
                model = build_model(config=run_config, num_classes=args.num_classes, device=device)
            else:
                from lora_slm.slm_setup import resolve_run_modes as resolve_run_modes_slm
                from lora_slm.slm_setup import build_run_config as build_run_config_slm
                from lora_slm.slm_setup import build_model as build_model_slm
                run_mode = resolve_run_modes_slm(config)[0]
                run_config = build_run_config_slm(config, run_mode=run_mode)
                model = build_model_slm(config=run_config, num_classes=args.num_classes, device=device)
            
            if run_config:
                if "training" not in run_config:
                    run_config["training"] = {}
                if hasattr(args, "grad_accum") and args.grad_accum is not None:
                    run_config["training"]["gradient_accumulation_steps"] = args.grad_accum
                if getattr(args, "local_epochs", None) is not None:
                    run_config["training"]["epochs"] = args.local_epochs
                    logger.info(f"Local epochs sobrescrito via CLI: {args.local_epochs}")
            
    model = model.to(device)
    loss = nn.CrossEntropyLoss()
    rs_global_acc = []
    rs_global_loss = []
    rs_ala_acc = []
    rs_local_acc = []
    rs_train_acc = []
    rs_post_p2p_acc = []
    rs_post_p2p_encounter_ids = []
    rs_p2p_data_sent_mb = []
    rs_p2p_data_sent_enc_ids = []
    # Métricas OTA (Fase 3): registram informações de cada encontro
    rs_ota_encounter_epochs = []   # Em qual época cada encontro ocorreu
    rs_ota_mean_distances = []     # Distância média (metros) dos TX ao Aggregator
    rs_ota_is_aggregator = []      # 1 se este cliente foi o Aggregator, 0 se TX
    
    try:
        is_clip_flag = (args.model == 'clip')
        is_slm_flag = (args.model == 'slm')

        raw_drift_clients = getattr(args, 'drift_clients', '0') or '0'
        drift_enabled = bool(getattr(args, 'drift', False))
        if drift_enabled:
            drift_client_set = resolve_drift_clients(raw_drift_clients, [args.client_idx])
            is_drifted_client = args.client_idx in drift_client_set
        else:
            is_drifted_client = False
        initial_phase = "phase1" if drift_enabled else None
        current_data_state = DriftPhase(initial_phase, 0.0)

        train_loader = load_data(args.dataset, args.client_idx, device, is_train=True, batch_size=args.batch_size, is_clip=is_clip_flag, is_slm=is_slm_flag, slm_config=run_config if is_slm_flag else None, phase=initial_phase, train_augment=args.train_augment)
        test_loader = load_data(args.dataset, args.client_idx, device, is_train=False, batch_size=args.batch_size, is_clip=is_clip_flag, is_slm=is_slm_flag, slm_config=run_config if is_slm_flag else None, phase=initial_phase)
        logger.info(f"Data loaded successfully (Phase: {initial_phase or 'default'}) - Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")
        if is_drifted_client:
            logger.info(f"[CONCEPT DRIFT ATIVADO] Cliente {args.client_idx} configurado para drift {args.drift_type.upper()} a partir do Round {args.drift_round}")

        # Otimização de Memória: pré-carregamento permanente removido. Os tensores da Phase 1 e Phase 2 
        # serão lidos sob demanda (lazy) durante a janela de transição do drift gradual.
        pass

    except Exception as e:
        logger.exception("Error loading data")
        sys.exit(1)
    
    if args.model == 'clip':
        ala = ALA_LoRA(args.client_idx, loss, train_loader, 32, 80, 1.0, device)
    else:
        ala = ALA(args.client_idx, loss, train_loader, 32, 80, 2, 1.0, device)
        
    time.sleep(10)
    
    if args.mode == 'centralized':
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            connected = False
            for attempt in range(10):
                try:
                    s.connect((args.host, args.port))
                    connected = True
                    break
                except OSError as e:
                    logger.warning(f"Connection failed, retrying in 5 seconds... (Attempt {attempt+1}/10)")
                    time.sleep(5)
            if not connected:
                logger.exception("Connection failed after multiple attempts")
                sys.exit(1)
            if args.model in ['slm', 'clip']:
                s.settimeout(1800)
            else:
                s.settimeout(120)
            previous_recv_state = {}
            previous_sent_state = {}
            phase1_train_cache = None
            phase2_train_cache = None
            phase1_test_cache = None
            phase2_test_cache = None
            send_data(s, args.client_idx)
            logger.info(f"Connected to server {args.host}:{args.port}")
            rs_ram_rss = []  # Lista para armazenar medições de RAM (RSS em MB) por round
            for round_num in range(args.rounds):
                current_round = round_num + 1
                logger.info(f"\n--- Round {current_round}/{args.rounds} ---")
                rss_start = log_memory_usage(current_round, "INÍCIO_ROUND", args.client_idx)

                # --- Detecção e Aplicação de Concept Drift ---
                desired_state = phase_for_round(current_round, args, is_drifted_client=is_drifted_client)
                if is_drifted_client and desired_state != current_data_state:
                    del train_loader, test_loader
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    if desired_state.phase == "blend":
                        logger.info("=" * 65)
                        logger.info(f"[CONCEPT DRIFT: GRADUAL] Cliente {args.client_idx} (Round {current_round}): alpha={desired_state.alpha:.2f} (Phase 2)")
                        logger.info("=" * 65)
                        if phase1_train_cache is None:
                            phase1_train_cache = read_client_data(args.dataset, args.client_idx, is_train=True, phase="phase1")
                            phase2_train_cache = read_client_data(args.dataset, args.client_idx, is_train=True, phase="phase2")
                            phase1_test_cache = read_client_data(args.dataset, args.client_idx, is_train=False, phase="phase1")
                            phase2_test_cache = read_client_data(args.dataset, args.client_idx, is_train=False, phase="phase2")
                        train_loader = load_blended_data(
                            args.dataset, args.client_idx, device, alpha=desired_state.alpha,
                            is_train=True, batch_size=args.batch_size, is_clip=is_clip_flag,
                            is_slm=is_slm_flag, slm_config=run_config if is_slm_flag else None,
                            phase1_tensors=phase1_train_cache, phase2_tensors=phase2_train_cache,
                            train_augment=args.train_augment,
                        )
                        test_loader = load_blended_data(
                            args.dataset, args.client_idx, device, alpha=desired_state.alpha,
                            is_train=False, batch_size=args.batch_size, is_clip=is_clip_flag,
                            is_slm=is_slm_flag, slm_config=run_config if is_slm_flag else None,
                            phase1_tensors=phase1_test_cache, phase2_tensors=phase2_test_cache,
                        )
                        log_memory_usage(current_round, f"PÓS_DRIFT_GRADUAL_α={desired_state.alpha:.2f}", args.client_idx)
                    else:
                        if phase1_train_cache is not None:
                            del phase1_train_cache, phase2_train_cache, phase1_test_cache, phase2_test_cache
                            phase1_train_cache = phase2_train_cache = phase1_test_cache = phase2_test_cache = None
                            gc.collect()
                            if device.type == 'cuda':
                                torch.cuda.empty_cache()
                        logger.info("=" * 65)
                        logger.info(f"[CONCEPT DRIFT] Cliente {args.client_idx} (Round {current_round}): operando em {str(desired_state.phase).upper()}")
                        logger.info("=" * 65)
                        train_loader = load_data(
                            args.dataset, args.client_idx, device, is_train=True,
                            batch_size=args.batch_size, is_clip=is_clip_flag, is_slm=is_slm_flag,
                            slm_config=run_config if is_slm_flag else None, phase=desired_state.phase,
                            train_augment=args.train_augment,
                        )
                        test_loader = load_data(
                            args.dataset, args.client_idx, device, is_train=False,
                            batch_size=args.batch_size, is_clip=is_clip_flag, is_slm=is_slm_flag,
                            slm_config=run_config if is_slm_flag else None, phase=desired_state.phase,
                        )
                        log_memory_usage(current_round, f"PÓS_DRIFT_{str(desired_state.phase).upper()}", args.client_idx)
                    ala.update_train_data(train_loader)
                    current_data_state = desired_state
                if args.model in ['clip', 'slm']:
                    server_paca, _ = recv_data(s)
                    if server_paca is None or server_paca == "end":
                        break
                    if server_paca in ["skip", "idle"]:
                        logger.info(f"Client {args.client_idx}: Round {current_round} - NÃO selecionado pelo servidor (idle nesta rodada).")
                        try:
                            if args.model == 'slm':
                                _ = recv_data(s)
                            else:
                                s.recv(3)
                        except Exception:
                            pass
                        rss_end = log_memory_usage(current_round, "IDLE_ROUND", args.client_idx)
                        rs_ram_rss.append(rss_end)
                        if device.type == 'cuda':
                            torch.cuda.empty_cache()
                        continue
                    if isinstance(server_paca, int) and not isinstance(server_paca, bool):
                        if server_paca != args.paca:
                            args.paca = server_paca
                            if "paca" in run_config.get("model", {}):
                                run_config["model"]["paca"]["upper_layers"] = server_paca
                    server_r, _ = recv_data(s)
                    if server_r is None or server_r == "end":
                        break
                    if isinstance(server_r, int) and not isinstance(server_r, bool):
                        if server_r != args.rank:
                            args.rank = server_r
                            if "lora" in run_config.get("model", {}):
                                run_config["model"]["lora"]["r"] = server_r
                global_state, _ = recv_data(s)
                if global_state in ["skip", "idle"]:
                    logger.info(f"Client {args.client_idx}: Round {current_round} - NÃO selecionado pelo servidor (idle nesta rodada).")
                    try:
                        s.recv(3)
                    except Exception:
                        pass
                    rss_end = log_memory_usage(current_round, "IDLE_ROUND", args.client_idx)
                    rs_ram_rss.append(rss_end)
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    continue
                if global_state is None or global_state == "end" or not isinstance(global_state, dict):
                    break
                prune, _ = recv_data(s)
                if prune is None or prune == "end":
                    break
                logger.info("Received global model.")
                client_dequant_start = time.time()
                if is_lhdq_encoded(global_state):
                    global_state = lhdq_decode(global_state, previous_recv_state)
                    previous_recv_state = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in global_state.items()}
                else:
                    if args.delta_coding:
                        previous_recv_state = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in global_state.items()}
                    else:
                        global_state = dequantization(global_state)
                client_dequant_time = time.time() - client_dequant_start
                if round_num + 1 >= 2 and prune == 1 and args.model == 'cnn':
                    ammount, _ = recv_data(s)
                astra_config, _ = recv_data(s)
                if not isinstance(astra_config, dict):
                    raise ValueError('Missing ASTRA curriculum message from PUMA server')
                eval_start = time.time()
                if round_num + 1 >= 2:
                    if args.model in ['clip', 'slm']:
                        old_local_weights = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
                    local = resize_model_to_pruned(model, global_state)
                    test_accuracy, test_loss = evaluate_model(local, test_loader)
                    if args.model in ['clip', 'slm']:
                        for n, p in model.named_parameters():
                            if p.requires_grad and n in old_local_weights:
                                if p.data.shape == old_local_weights[n].shape:
                                    p.data.copy_(old_local_weights[n])
                else:
                    test_accuracy, test_loss = evaluate_model(model, test_loader)
                client_pre_eval_time = time.time() - eval_start
                logger.info(f"Client {args.client_idx}: Global Model Test Accuracy: {test_accuracy:.2f}% | Test Loss: {test_loss:.4f}")
                rs_global_acc.append(test_accuracy)
                rs_global_loss.append(test_loss)
                train_start = time.time()
                updated_state, personalized_acc = local_training(
                    model=model, 
                    state_dict=global_state, 
                    prune=prune, 
                    train_loader=train_loader, 
                    test_loader=test_loader,
                    learning_rate=args.learning_rate, 
                    round_num=round_num + 1, 
                    alaarg=args.ala, 
                    ala=ala,
                    model_type=args.model, 
                    run_config=run_config if args.model in ['clip', 'slm'] else None,
                    grad_accum=getattr(args, 'grad_accum', 4),
                    astra_config=astra_config,
                    local_epochs=getattr(args, 'local_epochs', None),
                    local_objective=args.local_objective,
                    fake_quant_bits=args.fake_quant_bits,
                    qad_beta=args.qad_beta,
                    qad_temperature=args.qad_temperature,
                    qad_ce_weight=args.qad_ce_weight,
                    bin_distance_strength=args.bin_distance_strength,
                    fake_quant_layers=args.fake_quant_layers,
                    qad_mu=getattr(args, 'qad_mu', 0.0),
                )
                client_training_time = time.time() - train_start
                if personalized_acc is not None:
                    rs_ala_acc.append(personalized_acc)
                else:
                    rs_ala_acc.append(test_accuracy)
                logger.info(f"Local training completed in {client_training_time:.2f}s.")
                post_eval_start = time.time()
                if not args.skip_post_eval:
                    local_test_acc, local_test_loss = evaluate_model(model, test_loader)
                    rs_local_acc.append(local_test_acc)
                    if not args.skip_train_eval:
                        train_accuracy, train_loss = evaluate_model(model, train_loader)
                        rs_train_acc.append(train_accuracy)
                    else:
                        train_accuracy = 0.0
                        rs_train_acc.append(0.0)
                    logger.info(f"Client {args.client_idx}: Post-Training Test Accuracy: {local_test_acc:.2f}% | Training Accuracy: {train_accuracy:.2f}%")
                else:
                    local_test_acc = test_accuracy
                    train_accuracy = 0.0
                    rs_local_acc.append(test_accuracy)
                    rs_train_acc.append(0.0)
                client_post_eval_time = time.time() - post_eval_start
                quant_start = time.time()
                use_lhdq = (args.delta_coding and round_num >= 1 and previous_sent_state)
                if use_lhdq:
                    updated_state = lhdq_encode(updated_state, previous_sent_state)
                    previous_sent_state = lhdq_decode(updated_state, previous_sent_state)
                else:
                    if args.delta_coding:
                        previous_sent_state = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in updated_state.items()}
                    elif not getattr(args, 'no_quant', False):
                        updated_state = quantization(updated_state)
                client_quant_time = time.time() - quant_start
                client_eval_time = client_pre_eval_time + client_post_eval_time
                client_processing_overhead = client_eval_time + client_quant_time + client_dequant_time
                logger.info(f"Client {args.client_idx}: Tempos - treino={client_training_time:.2f}s, eval={client_eval_time:.2f}s, quant={client_quant_time:.2f}s, dequant={client_dequant_time:.2f}s")
                try:
                    send_data(s, updated_state)
                    send_data(s, len(train_loader.dataset) if astra_config.get('enabled') else len(train_loader))
                    send_data(s, args.ala)
                    send_data(s, client_training_time)
                    send_data(s, test_accuracy)
                    send_data(s, test_loss)
                    send_data(s, client_processing_overhead)
                    logger.info("Client update sent.")
                    if args.model == 'slm':
                        round_ack, _ = recv_data(s)
                        if round_ack is None:
                            break
                    else:
                        s.recv(3)
                    logger.info("Ready for next round...")
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    rss_end = log_memory_usage(current_round, "FIM_ROUND_PÓS_GC", args.client_idx)
                    rs_ram_rss.append(rss_end)
                except (OSError, BrokenPipeError, ConnectionResetError, socket.timeout) as e:
                    break
        save_results(args, rs_global_acc, rs_global_loss, rs_ala_acc, rs_local_acc, rs_train_acc, idx=args.client_idx, argalgo=args.ala, rs_ram_rss=rs_ram_rss)
        logger.info("\nTraining completed!")

    elif args.mode == 'decentralized':
        import json
        import threading
        logger.info(f"Client {args.client_idx}: Modo Descentralizado (D-PSGD) Ativado.")
        encounters_dir = Path(__file__).resolve().parents[1] / "results" / "encounters"
        in_memory_weights = {}
        in_memory_lock = threading.Lock()
        def wait_for_round_signal(encounters_dir: Path, round_num: int) -> bool:
            while True:
                if (encounters_dir / ".simulation_done").exists():
                    return False
                if (encounters_dir / f".start_round_{round_num}").exists():
                    return True
                time.sleep(1)
        def wait_for_encounter(encounters_dir: Path, client_idx: int, last_processed: int, current_round: int):
            while True:
                if (encounters_dir / ".simulation_done").exists():
                    return None
                if (encounters_dir / f".start_round_{current_round}").exists():
                    return "skip"
                encounter_files = list(encounters_dir.glob("encounter_*.json"))
                if encounter_files:
                    encounter_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
                    for ef in encounter_files:
                        try:
                            with open(ef, "r") as f:
                                data = json.load(f)
                            enc_id = data.get("encounter_id", 0)
                            if enc_id <= last_processed:
                                continue
                            clients_in_enc = data.get("clients", [])
                            if client_idx in clients_in_enc:
                                return data
                        except Exception:
                            pass
                time.sleep(1)
        def p2p_server_thread():
            server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind(('0.0.0.0', 9000))
            server_socket.listen(50)
            logger.info(f"Client {args.client_idx}: P2P Server listening on port 9000")
            while True:
                try:
                    conn, addr = server_socket.accept()
                    data, _ = recv_data(conn)
                    if data is not None:
                        sender_id, enc_id, state = data
                        with in_memory_lock:
                            if enc_id not in in_memory_weights:
                                in_memory_weights[enc_id] = {}
                            in_memory_weights[enc_id][sender_id] = state
                        logger.info(f"Client {args.client_idx}: Recebeu pesos do Cliente {sender_id} para encontro {enc_id}")
                    conn.close()
                except Exception as e:
                    logger.error(f"Erro no P2P Server: {e}")
        threading.Thread(target=p2p_server_thread, daemon=True).start()
        epoch = 1
        last_processed_encounter = 0
        max_epochs = args.max_epochs if args.max_epochs > 0 else float('inf')
        while epoch <= max_epochs:
            logger.info(f"Client {args.client_idx}: Aguardando inicio da Rodada {epoch-1}...")
            if not wait_for_round_signal(encounters_dir, epoch - 1):
                logger.info(f"Client {args.client_idx}: Sinal de fim de simulacao (.simulation_done) recebido!")
                break
            logger.info(f"\n--- Iniciando Epoca {epoch}{f'/{args.max_epochs}' if args.max_epochs > 0 else ''} (Rodada {epoch-1}) ---")
            if args.model in ['clip', 'slm']:
                if args.model == 'slm':
                    from lora_slm.sora import get_trainable_state_dict as get_trainable_state_dict_slm
                    dummy_state = get_trainable_state_dict_slm(model)
                else:
                    from lora_clip.sora import get_trainable_state_dict as get_trainable_state_dict_clip
                    dummy_state = get_trainable_state_dict_clip(model)
            else:
                dummy_state = model.state_dict()
            updated_state, personalized_acc = local_training(
                model=model,
                state_dict=dummy_state,
                prune=args.prune,
                train_loader=train_loader,
                test_loader=test_loader,
                learning_rate=args.learning_rate,
                round_num=epoch,
                alaarg=args.ala,
                ala=ala,
                model_type=args.model,
                run_config=run_config if args.model in ['clip', 'slm'] else None,
                grad_accum=getattr(args, 'grad_accum', 4)
            )
            # ── FASE 3: Avaliação de Treino (Pré-Encontro) ─────────────────────
            if not args.skip_post_eval:
                local_test_acc, _ = evaluate_model(model, test_loader)
                rs_local_acc.append(local_test_acc)
                if not args.skip_train_eval:
                    train_accuracy, _ = evaluate_model(model, train_loader)
                    rs_train_acc.append(train_accuracy)
                else:
                    rs_train_acc.append(0.0)
                logger.info(f"Client {args.client_idx}: Epoca {epoch} Local Test Acc: {local_test_acc:.2f}%")
            
            save_results(args, rs_global_acc, rs_global_loss, rs_ala_acc, rs_local_acc, rs_train_acc, 
                         idx=args.client_idx, argalgo=args.ala, 
                         rs_post_p2p_acc=rs_post_p2p_acc, 
                         rs_post_p2p_encounter_ids=rs_post_p2p_encounter_ids,
                         rs_p2p_data_sent_mb=rs_p2p_data_sent_mb,
                         rs_p2p_data_sent_enc_ids=rs_p2p_data_sent_enc_ids)
            
            # ── FASE 4: Sinalizar conclusão da época ────────────────────────
            (encounters_dir / f".epoch_done_client_{args.client_idx}").touch()
            logger.info(f"Client {args.client_idx}: Epoca concluida. Aguardando encontro P2P...")
            
            # ── FASE 5: Aguardar e Processar Encontro ───────────────────────
            encounter_data = wait_for_encounter(encounters_dir, args.client_idx, last_processed_encounter, current_round=epoch)
            
            if encounter_data is None:
                logger.info(f"Client {args.client_idx}: Sinal de fim de simulacao recebido. Encerrando.")
                break
                
            if encounter_data == "skip":
                logger.info(f"Client {args.client_idx}: Encontro nao ocorreu para mim nesta rodada. Avancando para prox epoca.")
                epoch += 1
                continue
                
            enc_id = encounter_data.get("encounter_id", 0)
            clients_in_encounter = encounter_data.get("clients", [])
            etc_seconds = encounter_data.get("etc_seconds", 60)
            
            # Converter chaves do JSON de volta para int
            positions = {int(k): tuple(v) for k, v in encounter_data.get("positions", {}).items()}
            
            if isinstance(etc_seconds, str) and etc_seconds == "Carros Parados":
                poll_timeout = 115 
            else:
                poll_timeout = max(5, int(etc_seconds - 5))
                
            # Eleição do Aggregator via Medoid
            from v2v_fl.over_the_air.ota_channel import find_medoid
            aggregator_id = find_medoid(positions)
            is_aggregator = (args.client_idx == aggregator_id)
            
            logger.info(f"Client {args.client_idx}: [D-PSGD] Encontro {enc_id} detectado! ETC={etc_seconds}s.")
            logger.info(f"Client {args.client_idx}: Aggregator eleito: {aggregator_id}. Sou aggregator? {is_aggregator}")
            
            # Calcular distância média TX→Aggregator para métricas OTA
            # (disponível para todos os clientes, pois todos lêem o JSON)
            from v2v_fl.over_the_air.ota_channel import distances_from_positions
            _, enc_distances = distances_from_positions(positions, aggregator_id)
            enc_mean_distance = float(np.mean(enc_distances)) if len(enc_distances) > 0 else 0.0
            
            # ── FASE 6: Troca P2P e Agregação (D-PSGD Assimétrico) ──────────────
            if args.model == 'clip':
                from lora_clip.sora import get_trainable_state_dict
                snapshot = get_trainable_state_dict(model)
            else:
                import copy
                snapshot = copy.deepcopy(model.state_dict())
                
            other_clients = [c for c in clients_in_encounter if c != args.client_idx]
            
            # 1. Transmissores enviam seus pesos para o Aggregator
            if not is_aggregator:
                target_host = f"fl-client-v2v-{aggregator_id}"
                sent = False
                for attempt in range(poll_timeout):
                    try:
                        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                            s.settimeout(2.0)
                            s.connect((target_host, 9000))
                            import pickle
                            snapshot_bytes = len(pickle.dumps((args.client_idx, enc_id, snapshot)))
                            rs_p2p_data_sent_mb.append(snapshot_bytes / (1024 * 1024))
                            rs_p2p_data_sent_enc_ids.append(enc_id)
                            send_data(s, (args.client_idx, enc_id, snapshot))
                        logger.info(f"Client {args.client_idx}: Enviou pesos para o Aggregator {target_host} ({snapshot_bytes / (1024*1024):.2f} MB)")
                        sent = True
                        break
                    except (ConnectionRefusedError, socket.timeout):
                        time.sleep(1)
                if not sent:
                    logger.warning(f"Client {args.client_idx}: Falhou ao enviar pesos para o Aggregator após {poll_timeout}s")

                # Aguardar resposta do Aggregator (pesos consolidados)
                logger.info(f"Client {args.client_idx}: Aguardando resposta do Aggregator {aggregator_id}...")
                received_states = []
                for attempt in range(poll_timeout):
                    with in_memory_lock:
                        if enc_id in in_memory_weights and aggregator_id in in_memory_weights[enc_id]:
                            received_states.append(in_memory_weights[enc_id][aggregator_id])
                            break
                    time.sleep(1)

            # 2. Aggregator recebe de todos os transmissores e consolida
            if is_aggregator:
                logger.info(f"Client {args.client_idx}: Aguardando receber pesos dos transmissores {other_clients}...")
                received_states = []
                for attempt in range(poll_timeout):
                    with in_memory_lock:
                        if enc_id in in_memory_weights:
                            missing = [c for c in other_clients if c not in in_memory_weights[enc_id]]
                            if not missing:
                                for c in other_clients:
                                    received_states.append(in_memory_weights[enc_id][c])
                                break
                    time.sleep(1)

            # 3. Consolidação (No Aggregator) ou Atualização (Nos Transmissores)
            if (is_aggregator and len(received_states) == len(other_clients)) or (not is_aggregator and len(received_states) == 1):

                # ── AGGREGATOR: Pipeline OTA (Over-the-Air) ──────────────────
                if is_aggregator:
                    logger.info(f"Client {args.client_idx}: Todos os pesos recebidos! Iniciando agregação OTA...")

                    from v2v_fl.over_the_air.ota_channel import (
                        distances_from_positions,
                        build_channel_matrices,
                        compute_noise_variance,
                    )
                    from v2v_fl.over_the_air.ota_aggregation import (
                        compute_weight_variance,
                        mmse_beamforming,
                        apply_ota_channel,
                    )

                    # Passo 3a: Montar o dicionário {client_id: state_dict} dos transmissores
                    tx_state_dicts = {}
                    for i, c in enumerate(other_clients):
                        tx_state_dicts[c] = received_states[i]

                    # Passo 3b: Calcular distâncias geográficas (SUMO) entre cada
                    # transmissor e o aggregator (eu)
                    transmitter_ids, distances = distances_from_positions(positions, aggregator_id)
                    logger.info(f"Client {args.client_idx}: Distâncias aos transmissores: "
                                f"{dict(zip(transmitter_ids, distances.tolist()))}")

                    # Passo 3c: n_samples uniforme (FedAvg sem ponderação por dataset)
                    n_tx = len(transmitter_ids)
                    n_samples = np.ones(n_tx, dtype=np.float64)

                    # Passo 3d: Construir as matrizes de canal (Path Loss + Rayleigh Fading)
                    # n_antennas = 8 é o padrão do paper de referência
                    N_ANTENNAS = 8
                    EPSILON = 0.1  # Erro de estimação do canal (10%)
                    H_est, H_true, H_scaled, path_loss = build_channel_matrices(
                        distances, N_ANTENNAS, n_samples, epsilon=EPSILON,
                    )

                    # Passo 3e: Calcular a variância dos pesos de cada transmissor
                    # (usado para normalizar os pesos antes da transmissão)
                    variances, model_size = compute_weight_variance(tx_state_dicts)
                    weight_vars = np.array([variances[tid] for tid in transmitter_ids])

                    # Passo 3f: Calcular o beamforming MMSE (vetor de recepção f' e
                    # escalares de transmissão b_k)
                    f_prime, transmit_scalars = mmse_beamforming(H_est, weight_vars, n_samples)

                    # Passo 3g: Calcular a variância do ruído térmico do receptor
                    noise_var = compute_noise_variance(bandwidth_hz=100e3)

                    # Passo 3h: Simular a transmissão Over-the-Air!
                    # Esta função aplica: normalização → pré-codificação → canal → ruído
                    # O resultado é a média ponderada degradada pelo canal de rádio
                    ota_aggregated = apply_ota_channel(
                        state_dicts=tx_state_dicts,
                        transmitter_ids=transmitter_ids,
                        n_samples=n_samples,
                        H_true=H_true,
                        transmit_scalars=transmit_scalars,
                        f_prime=f_prime,
                        noise_variance=noise_var,
                        weight_variances=weight_vars,
                    )
                    logger.info(f"Client {args.client_idx}: Agregação OTA concluída com sucesso!")

                    # Passo 3i: FedAvg final — média entre o resultado OTA (transmissores)
                    # e o modelo local do aggregator (que não viajou pelo ar)
                    for k in snapshot.keys():
                        ota_val = ota_aggregated[k].float()
                        local_val = snapshot[k].float()
                        # Média simples: (meu_modelo + modelo_OTA) / 2
                        snapshot[k] = ((local_val + ota_val) / 2.0).to(snapshot[k].dtype)

                    # Carregar o modelo agregado no PyTorch
                    if args.model in ['clip', 'slm']:
                        if args.model == 'clip':
                            from lora_clip.sora import set_trainable_state_dict
                            set_trainable_state_dict(model, snapshot)
                        else:
                            from lora_slm.sora import set_trainable_state_dict as set_trainable_state_dict_slm
                            set_trainable_state_dict_slm(model, snapshot)
                    else:
                        model.load_state_dict(snapshot)

                # ── TRANSMISSOR: Apenas carrega o modelo recebido do Aggregator ──
                else:
                    logger.info(f"Client {args.client_idx}: Pesos consolidados recebidos do Aggregator!")
                    # O Transmissor recebe o modelo já agregado (OTA + local do Aggregator)
                    # e simplesmente o carrega como seu novo modelo local
                    aggregated_state = received_states[0]

                    if args.model in ['clip', 'slm']:
                        for k in snapshot.keys():
                            snapshot[k].copy_(aggregated_state[k].to(snapshot[k].dtype))
                        if args.model == 'clip':
                            from lora_clip.sora import set_trainable_state_dict
                            set_trainable_state_dict(model, snapshot)
                        else:
                            from lora_slm.sora import set_trainable_state_dict as set_trainable_state_dict_slm
                            set_trainable_state_dict_slm(model, snapshot)
                    else:
                        for k in snapshot.keys():
                            snapshot[k] = aggregated_state[k].to(snapshot[k].dtype)
                        model.load_state_dict(snapshot)

                # 4. Aggregator envia o resultado de volta para os transmissores
                if is_aggregator:
                    for c in other_clients:
                        target_host = f"fl-client-v2v-{c}"
                        sent = False
                        for attempt in range(5): # Tentativas rápidas, eles já estão esperando
                            try:
                                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                                    s.settimeout(2.0)
                                    s.connect((target_host, 9000))
                                    import pickle
                                    snapshot_bytes = len(pickle.dumps((args.client_idx, enc_id, snapshot)))
                                    rs_p2p_data_sent_mb.append(snapshot_bytes / (1024 * 1024))
                                    rs_p2p_data_sent_enc_ids.append(enc_id)
                                    send_data(s, (args.client_idx, enc_id, snapshot))
                                logger.info(f"Client {args.client_idx}: Retornou pesos consolidados para {target_host}")
                                sent = True
                                break
                            except (ConnectionRefusedError, socket.timeout):
                                time.sleep(1)
                        if not sent:
                            logger.warning(f"Client {args.client_idx}: Falhou ao retornar pesos consolidados para {target_host}")

                # Limpar RAM
                with in_memory_lock:
                    if enc_id in in_memory_weights:
                        del in_memory_weights[enc_id]

                # ── FASE 7: Avaliação Pós-Agregação ──────────────────────
                if not args.skip_post_eval:
                    post_p2p_acc, _ = evaluate_model(model, test_loader)
                    logger.info(f"Client {args.client_idx}: Post-D-PSGD Test Accuracy: {post_p2p_acc:.2f}%")
                    rs_post_p2p_acc.append(post_p2p_acc)
                    rs_post_p2p_encounter_ids.append(enc_id)
                
                # Registrar métricas OTA deste encontro (dentro ou fora do skip_post_eval)
                rs_ota_encounter_epochs.append(epoch)
                rs_ota_mean_distances.append(enc_mean_distance)
                rs_ota_is_aggregator.append(1 if is_aggregator else 0)
                
                if not args.skip_post_eval:
                    save_results(args, rs_global_acc, rs_global_loss, rs_ala_acc, rs_local_acc, rs_train_acc, 
                                 idx=args.client_idx, argalgo=args.ala, 
                                 rs_post_p2p_acc=rs_post_p2p_acc, 
                                 rs_post_p2p_encounter_ids=rs_post_p2p_encounter_ids,
                                 rs_p2p_data_sent_mb=rs_p2p_data_sent_mb,
                                 rs_p2p_data_sent_enc_ids=rs_p2p_data_sent_enc_ids,
                                 rs_ota_encounter_epochs=rs_ota_encounter_epochs,
                                 rs_ota_mean_distances=rs_ota_mean_distances,
                                 rs_ota_is_aggregator=rs_ota_is_aggregator)

                # Sinalizar ao SUMO que a troca terminou
                (encounters_dir / f".done_enc_{enc_id}_client_{args.client_idx}").touch()
                logger.info(f"Client {args.client_idx}: Agregacao concluida. .done_enc enviado.")
            else:
                logger.warning(f"Client {args.client_idx}: Timeout ({poll_timeout}s) esperando pesos. Recebeu {len(received_states)}/{len(other_clients)}.")
                (encounters_dir / f".done_enc_{enc_id}_client_{args.client_idx}").touch()

            last_processed_encounter = enc_id
            epoch += 1

        # Ao final do max_epochs ou simulation_done
        logger.info(f"Client {args.client_idx}: Loop descentralizado finalizado.")
        save_results(args, rs_global_acc, rs_global_loss, rs_ala_acc, rs_local_acc, rs_train_acc, 
                     idx=args.client_idx, argalgo=args.ala, 
                     rs_post_p2p_acc=rs_post_p2p_acc, 
                     rs_post_p2p_encounter_ids=rs_post_p2p_encounter_ids,
                     rs_p2p_data_sent_mb=rs_p2p_data_sent_mb,
                     rs_p2p_data_sent_enc_ids=rs_p2p_data_sent_enc_ids,
                     rs_ota_encounter_epochs=rs_ota_encounter_epochs,
                     rs_ota_mean_distances=rs_ota_mean_distances,
                     rs_ota_is_aggregator=rs_ota_is_aggregator)
        logger.info("\nTraining completed!")

if __name__ == '__main__':
    main()
