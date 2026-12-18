"""Memory-bounded BF16 text loading. No inference, network, or disk writes on import."""
from pathlib import Path
from contextlib import ExitStack
import json

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open


class ShardedRows(nn.Module):
    """Equivalent to row-wise concatenate then embedding, without materializing 41 GB."""
    def __init__(self, tables, shape):
        super().__init__()
        self.tables = tuple(tables)
        if (not tables or any(t.device.type != "cpu" or t.requires_grad or t.ndim != 2 or
                              t.shape[1] != shape[1] or t.dtype != tables[0].dtype for t in tables)
                or sum(t.shape[0] for t in tables) != shape[0]):
            raise ValueError("Incorrect n-gram slices")
        self.ends = torch.tensor([t.shape[0] for t in tables]).cumsum(0)
        # The Transformers PLE caller checks .weight.device to choose lookup placement.
        self.register_buffer("weight", torch.empty(0, dtype=tables[0].dtype), persistent=False)

    def forward(self, ids):
        flat = ids.cpu().reshape(-1)
        if flat.numel() and (flat.min() < 0 or flat.max() >= self.ends[-1]):
            raise IndexError("Invalid n-gram index")
        selected = torch.bucketize(flat, self.ends, right=True)
        result = self.tables[0].new_empty((len(flat),self.tables[0].shape[1]))
        for i in selected.unique().tolist():
            where = (selected == i).nonzero().flatten()
            offset = int(self.ends[i-1]) if i else 0
            result.index_copy_(0, where, self.tables[i].index_select(0, flat[where]-offset))
        return result.view(*ids.shape,-1).to(ids.device)


class StreamedExperts(nn.Module):
    """Transfer only this block's frozen experts. Recompute on backward for input/router gradients."""
    def __init__(self, original):
        super().__init__()
        self.bank = original
        if set(dict(original.named_parameters())) != {"gate_up_proj","down_proj"}:
            raise ValueError("Unexpected expert layout")
        if any(p.requires_grad or p.device.type != "cpu" for p in original.parameters()):
            raise ValueError("Experts must be frozen on the host")

    def compute(self, x, top_ids, weights):
        layer = {k:v.to(x.device) for k,v in self.bank.named_parameters()}
        return torch.func.functional_call(self.bank, layer, (x, top_ids, weights), strict=True)

    def forward(self, x, top_ids, weights):
        if torch.is_grad_enabled() and (x.requires_grad or weights.requires_grad):
            return checkpoint(self.compute, x, top_ids, weights, use_reentrant=False)
        return self.compute(x, top_ids, weights)


def load_text(directory, device):
    """Caller must verify all files first. Only the text backbone and LM head are needed."""
    from accelerate import init_empty_weights
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    directory = Path(directory)
    cfg = Qwen4MoeTextConfig.from_dict(json.loads((directory/"config.json").read_bytes())["text_config"])
    cfg.use_cache = False
    cfg._experts_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForCausalLM(cfg)
    model.requires_grad_(False)
    index = json.loads((directory/"model.safetensors.index.json").read_bytes())["weight_map"]
    text = {k.replace("model.language_model.","model."):k for k in index
            if k.startswith("model.language_model.") or k=="lm_head.weight"}
    original = model.state_dict()
    tables = {}
    with ExitStack() as stack:
        files = {}
        for key, actual in text.items():
            filename = index[actual]
            if Path(filename).name != filename:
                raise ValueError("Unsafe shard name")
            if filename not in files:
                files[filename] = stack.enter_context(safe_open(directory/filename, framework="pt", device="cpu"))
            value = files[filename].get_tensor(actual)
            if ".ngram_embedding.shard_" in key:
                prefix, tail = key.split(".shard_")
                tables.setdefault(prefix, {})[int(tail.split(".")[0])] = value
                continue
            if key not in original or value.shape != original[key].shape:
                raise ValueError("Unexpected tensor "+key)
            if value.dtype not in (torch.bfloat16,torch.int64):
                raise ValueError("Unexpected dtype "+key)
            owner, attr = key.rsplit(".",1)
            block = model.get_submodule(owner)
            if ".mlp.experts." not in key:
                value = value.to(device)
            if attr in block._parameters:
                setattr(block,attr,nn.Parameter(value,requires_grad=False))
            else:
                setattr(block,attr,value)
    for prefix, pieces in tables.items():
        if set(pieces) != set(range(cfg.split_ngram_parts)):
            raise ValueError("Incomplete n-gram table")
        model.set_submodule(prefix,ShardedRows([pieces[i] for i in range(len(pieces))],
                                              original[prefix+".weight"].shape))
    for layer in model.model.layers:
        layer.mlp.experts = StreamedExperts(layer.mlp.experts)
    for module in model.modules():
        if isinstance(module,ShardedRows):
            continue
        for name, buf in module.named_buffers(recurse=False):
            setattr(module,name,buf.to(device))
    if any(t.is_meta for t in list(model.parameters())+list(model.buffers())):
        raise RuntimeError("Unloaded text weights")
    return model.eval()
