from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn


def compute_new_intermediate_size(old_size: int, prune_ratio: float, alignment: int = 16) -> int:
    if not (0.0 < prune_ratio < 0.9):
        raise ValueError("prune_ratio must be strictly between 0.0 and 0.9")
    raw_new = int(old_size * (1.0 - prune_ratio))
    aligned = (raw_new // alignment) * alignment
    return max(alignment, aligned)


def _slice_linear_out(layer: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    keep_idx = keep_idx.to(layer.weight.device)
    new_layer = nn.Linear(
        in_features=layer.in_features,
        out_features=len(keep_idx),
        bias=layer.bias is not None,
        dtype=layer.weight.dtype,
        device=layer.weight.device,
    )
    with torch.no_grad():
        new_layer.weight.copy_(layer.weight[keep_idx, :])
        if layer.bias is not None:
            new_layer.bias.copy_(layer.bias[keep_idx])
    return new_layer


def _slice_linear_in(layer: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    keep_idx = keep_idx.to(layer.weight.device)
    new_layer = nn.Linear(
        in_features=len(keep_idx),
        out_features=layer.out_features,
        bias=layer.bias is not None,
        dtype=layer.weight.dtype,
        device=layer.weight.device,
    )
    with torch.no_grad():
        new_layer.weight.copy_(layer.weight[:, keep_idx])
        if layer.bias is not None:
            new_layer.bias.copy_(layer.bias)
    return new_layer


def collect_mlp_activation_norms(
    model, tokenizer, calibration_texts: list[str]
) -> list[torch.Tensor]:
    """Capture mean |SiLU(gate(x)) * up(x)| entering down_proj across calibration tickets."""
    layers = model.model.layers
    num_layers = len(layers)
    sums = [torch.zeros(model.config.intermediate_size, dtype=torch.float32) for _ in range(num_layers)]
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, args):
            hidden = args[0].detach().float()  # [1, seq_len, intermediate_size]
            if hidden.dim() == 3:
                sums[layer_idx] += hidden.abs().mean(dim=(0, 1)).cpu()
            else:
                sums[layer_idx] += hidden.abs().mean(dim=0).cpu()

        return hook

    for i, layer in enumerate(layers):
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(i)))

    model.eval()
    try:
        with torch.inference_mode():
            for text in calibration_texts:
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
                model(**inputs)
    finally:
        for h in hooks:
            h.remove()

    n = max(1, len(calibration_texts))
    return [s / n for s in sums]


def prune_qwen3_mlp(
    model,
    tokenizer,
    prune_ratio: float = 0.20,
    method: Literal["activation", "magnitude"] = "activation",
    calibration_texts: list[str] | None = None,
    alignment: int = 16,
) -> dict:
    """Physically prune coupled SwiGLU neuron pairs across all Qwen3DecoderLayer MLPs."""
    params_before = sum(p.numel() for p in model.parameters())
    old_size = int(model.config.intermediate_size)
    new_size = compute_new_intermediate_size(old_size, prune_ratio, alignment)

    use_activation = method == "activation" and bool(calibration_texts)
    act_norms = collect_mlp_activation_norms(model, tokenizer, calibration_texts) if use_activation else None

    for layer_idx, decoder_layer in enumerate(model.model.layers):
        mlp = decoder_layer.mlp
        gate_w = mlp.gate_proj.weight.data.float()  # [intermediate, hidden]
        up_w = mlp.up_proj.weight.data.float()      # [intermediate, hidden]
        down_w = mlp.down_proj.weight.data.float()  # [hidden, intermediate]

        down_score = down_w.norm(p=2, dim=0)  # [intermediate]

        if use_activation and act_norms is not None:
            # Activation-aware score: output weight magnitude * real hidden activation magnitude
            importance = down_score * act_norms[layer_idx].to(down_score.device)
        else:
            # Pure weight-magnitude score mirroring SwiGLU multiplicative flow
            gate_score = gate_w.norm(p=2, dim=1)
            up_score = up_w.norm(p=2, dim=1)
            importance = gate_score * up_score * down_score

        _, top_idx = torch.topk(importance, k=new_size, largest=True)
        keep_idx = top_idx.sort().values  # Ascending order keeps weights cleanly aligned

        mlp.gate_proj = _slice_linear_out(mlp.gate_proj, keep_idx)
        mlp.up_proj = _slice_linear_out(mlp.up_proj, keep_idx)
        mlp.down_proj = _slice_linear_in(mlp.down_proj, keep_idx)
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = new_size

    # CRITICAL: update config so AutoModelForCausalLM.from_pretrained loads pruned shapes!
    model.config.intermediate_size = new_size

    params_after = sum(p.numel() for p in model.parameters())
    removed = params_before - params_after
    return {
        "method": "activation" if use_activation else "magnitude",
        "old_intermediate_size": old_size,
        "new_intermediate_size": new_size,
        "mlp_neurons_pruned_pct": round((1.0 - new_size / old_size) * 100, 2),
        "params_before_m": round(params_before / 1e6, 2),
        "params_after_m": round(params_after / 1e6, 2),
        "params_removed_m": round(removed / 1e6, 2),
        "total_params_reduction_pct": round((removed / params_before) * 100, 2),
    }


def save_pruned_model(model, tokenizer, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)