import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _quantized_weight_names(model: nn.Module, layer_policy: str = "all"):
    names = [name for name, param in model.named_parameters()
             if param.requires_grad and name.endswith("weight")]
    if layer_policy == "all":
        return set(names)
    if layer_policy == "hidden":
        return set(names[1:-1]) if len(names) > 2 else set()
    raise ValueError(f"Unknown fake-quant layer policy: {layer_policy}")


def symmetric_fake_quantize(tensor: torch.Tensor, bits: int = 8):
    """Return dequantized symmetric integer values and their quantization step."""
    if bits < 2 or bits > 16:
        raise ValueError("fake quantization bits must be in [2, 16]")
    qmax = 2 ** (bits - 1) - 1
    max_val = tensor.detach().abs().max()
    step = max_val / qmax if max_val > 1e-12 else tensor.new_tensor(1.0)
    quantized = torch.clamp(torch.round(tensor / step), -qmax, qmax) * step
    return quantized, step


def fake_quantize_model_weights_(model: nn.Module, bits: int = 8,
                                 layer_policy: str = "all"):
    """Fake-quantize trainable weights in-place and return float master backups.

    Call before the student forward pass, run backward while the quantized
    values are installed, then restore with ``restore_master_weights_`` before
    the optimizer step. This provides a simple STE-like QAT/QAD path while the
    optimizer continues updating full-precision master weights.
    """
    selected = _quantized_weight_names(model, layer_policy)
    backups = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in selected:
                continue
            backups[name] = param.detach().clone()
            quantized, _ = symmetric_fake_quantize(param, bits)
            param.copy_(quantized)
    return backups


def restore_master_weights_(model: nn.Module, backups: dict):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in backups:
                param.copy_(backups[name])


def apply_bin_distance_gradients_(model: nn.Module, bits: int = 8,
                                  strength: float = 1.0,
                                  layer_policy: str = "all"):
    """Modulate gradients using normalized distance to quantization bins.

    This is a stabilized QRPK-inspired variant: the normalized distance lies
    approximately in [0, 0.5], and the multiplier is ``1 + strength*distance``.
    Hence a zero strength is an exact no-op and gradients do not collapse near
    bins as they can under direct multiplication by a very small raw distance.
    """
    if strength < 0:
        raise ValueError("bin-distance gradient strength must be non-negative")
    selected = _quantized_weight_names(model, layer_policy)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in selected or param.grad is None:
                continue
            quantized, step = symmetric_fake_quantize(param, bits)
            normalized_distance = (param - quantized).abs() / step.clamp_min(1e-12)
            param.grad.mul_(1.0 + strength * normalized_distance)

def dequantization(global_state: dict) -> dict:
    """Reverte a quantização int8 para tensores float normais."""
    dequantized_state_dict = {}
    for k, v in global_state.items():
        if isinstance(v, dict) and v.get('dtype') == 'quantized_int8':
            scale = v['scale']
            dequantized_state_dict[k] = v['weights'].float() * scale
        else:
            dequantized_state_dict[k] = v
    return dequantized_state_dict

def quantization(state_dict: dict) -> dict:
    """Comprime tensores float para int8 a fim de economizar banda."""
    quantized_state_dict = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            max_val = torch.max(torch.abs(v))
            scale = max_val / 127.0 if max_val > 1e-8 else torch.tensor(1.0, device=v.device, dtype=v.dtype)
            quantized_weights = torch.clamp((v / scale).round(), -128, 127).to(torch.int8)
            quantized_state_dict[k] = {
                'dtype': 'quantized_int8',
                'scale': scale,
                'weights': quantized_weights
            }
        else:
            quantized_state_dict[k] = v
    return quantized_state_dict

def evaluate_model(model: nn.Module, data_loader: DataLoader):
    """Avalia o modelo e retorna (Acurácia, Loss Média)."""
    model.eval()
    correct = 0
    total = 0
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    device = next(model.parameters()).device
    
    #print(f"\n[DIAGNÓSTICO] Iniciando evaluate_model no device: {device}")
    
    with torch.no_grad():
        model_dtype = next(model.parameters()).dtype
        for batch_idx, (x, y) in enumerate(data_loader):
            y = y.to(device)
            
            if isinstance(x, torch.Tensor):
                if x.is_floating_point():
                    x = x.to(device, dtype=model_dtype)
                else:
                    x = x.to(device)
            else:
                # É um dicionário ou BatchFeature (SLM)
                for k in list(x.keys()):
                    if getattr(x[k], "is_floating_point", lambda: False)():
                        x[k] = x[k].to(device, dtype=model_dtype)
                    else:
                        x[k] = x[k].to(device)
            
            # TESTE A: Verificando os Tipos de Dados (A Teoria do Conflito de Tipos)
            #print(f"[Teste A] Tipo da imagem (x): {x.dtype} | Shape: {x.shape}")
            #print(f"[Teste A] Tipo do parâmetro do modelo: {next(model.parameters()).dtype}")
            
            # TESTE B: Isolando o Forward Pass
            # Alinha o autocast ao dtype real do modelo (bfloat16 para SLM, float16 para CLIP, etc.)
            autocast_dtype = model_dtype if model_dtype in (torch.float16, torch.bfloat16) else (torch.float16 if device.type == 'cuda' else torch.bfloat16)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                if not isinstance(x, torch.Tensor):
                    output = model(**x)
                else:
                    output = model(x)
            
            if isinstance(output, dict):
                output = output.get("logits", output)
                
            y = y.view(-1)
            
            # TESTE C: Verificando valores corrompidos (A Teoria da Divisão por Zero)
            if torch.isnan(output).any():
                print(f"[Teste C] ALERTA: A saída do modelo gerou NaNs (valores infinitos ou inválidos)!")
                
            loss = loss_fn(output, y)
            
            # TESTE D: Isolando a sincronização com a CPU
            # print(f"[Teste D] Chamando loss.item()...")
            total_loss += loss.item()
            #print(f"[Teste D] loss.item() extraído!")
            
            _, predicted = torch.max(output, 1)
            total += y.size(0)
            
            #print(f"[Teste D] Chamando sum().item()...")
            correct += (predicted == y).sum().item()
            #print(f"[Teste D] sum().item() extraído! Batch concluído.\n")

    accuracy = 100 * correct / total
    average_loss = total_loss / len(data_loader)
    return accuracy, average_loss

def set_parameters(model: nn.Module, state_new: nn.Module):
    """Copia os parâmetros de um modelo para outro in-place."""
    for new_param, old_param in zip(state_new.parameters(), model.parameters()):
        old_param.data = new_param.data.clone().to(device=old_param.device, dtype=old_param.dtype)
        
def resize_model_to_pruned(model: nn.Module, pruned_dict: dict) -> nn.Module:
    """ Redimensiona o modelo existente para as dimensões podadas preservando device, dtype e requires_grad """
    with torch.no_grad():
        for name, param in list(model.named_parameters()):
            if name in pruned_dict:
                pruned_weight = pruned_dict[name]
                if not isinstance(pruned_weight, torch.Tensor):
                    pruned_weight = torch.as_tensor(pruned_weight)
                
                target_weight = pruned_weight.to(device=param.device, dtype=param.dtype)
                
                if param.shape != target_weight.shape:
                    # print(f"Redimensionando {name}: {param.shape} -> {target_weight.shape}", flush=True)
                    new_param = nn.Parameter(target_weight, requires_grad=param.requires_grad)
                    
                    if '.' in name:
                        parts = name.split('.')
                        module = model
                        for part in parts[:-1]:
                            module = getattr(module, part)
                        setattr(module, parts[-1], new_param)
                        if hasattr(module, 'r') and 'lora_A' in name:
                            module.r = target_weight.shape[0]
                            if hasattr(module, 'lora_alpha') and hasattr(module, 'scaling'):
                                base_r = getattr(module, 'base_r', 8)
                                module.scaling = module.lora_alpha / base_r
                        
                        # PEFT LoraLayer support
                        if 'lora_A.default.weight' in name:
                            lora_layer = model
                            for part in parts[:-3]:
                                lora_layer = getattr(lora_layer, part)
                            if hasattr(lora_layer, 'r') and isinstance(lora_layer.r, dict) and 'default' in lora_layer.r:
                                lora_layer.r['default'] = target_weight.shape[0]
                                if hasattr(lora_layer, 'lora_alpha') and 'default' in lora_layer.lora_alpha:
                                    base_r = getattr(lora_layer, 'base_r', {}).get('default', 8) if hasattr(lora_layer, 'base_r') and isinstance(lora_layer.base_r, dict) else 8
                                    lora_layer.scaling['default'] = lora_layer.lora_alpha['default'] / base_r
                    else:
                        setattr(model, name, new_param)
                else:
                    param.data.copy_(target_weight)
    return model
