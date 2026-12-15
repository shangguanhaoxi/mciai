import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoImageProcessor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

def load_vision(path, device):
    path = Path(path)
    cfg = Qwen3_5VisionConfig(**json.loads((path/'config.json').read_text())['vision_config'])
    assert (cfg.depth,cfg.hidden_size,cfg.patch_size,cfg.spatial_merge_size)==(27,1152,16,2)
    cfg._attn_implementation = 'sdpa'
    model = Qwen3_5VisionModel(cfg).to(dtype=torch.bfloat16)
    index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    expected = model.state_dict()
    # Match exact complete prefix, not arbitrary substring.
    prefixes = [p for p in ('model.visual.','visual.') if p+'patch_embed.proj.weight' in index]
    if len(prefixes)!=1: raise RuntimeError(f'Unexpected vision prefixes: {prefixes}')
    prefix = prefixes[0]
    keys = {k[len(prefix):]:v for k,v in index.items() if k.startswith(prefix)}
    missing, extra = set(expected)-set(keys),set(keys)-set(expected)
    if missing or extra: raise RuntimeError(f'Vision weight mismatch missing={missing}, extra={extra}')
    with torch.no_grad():
        for shard in sorted(set(keys.values())):
            with safe_open(str(path/shard),framework='pt',device='cpu') as f:
                for k,s in keys.items():
                    if s==shard:
                        t=f.get_tensor(prefix+k)
                        if t.shape!=expected[k].shape: raise RuntimeError(f'Shape mismatch {k}')
                        expected[k].copy_(t)
    model.requires_grad_(False).eval().to(device)
    processor = AutoImageProcessor.from_pretrained(str(path),local_files_only=True)
    return model,processor

def restore(z):
    return z.reshape(8,8,2,2,-1).permute(0,2,1,3,4).reshape(256,-1)

def check_processor(processor):
    # A 256px image with a unique monotonic intensity in every 16px patch.
    arr=np.repeat(np.repeat(np.arange(256,dtype=np.uint8).reshape(16,16),16,0),16,1)
    im=Image.fromarray(np.stack([arr]*3,axis=-1))
    b=processor(images=[im],return_tensors='pt')
    assert b['image_grid_thw'].tolist()==[[1,16,16]], b['image_grid_thw']
    p=b['pixel_values']
    assert p.shape[0]==256
    ranks=p.float().mean(dim=1).argsort().argsort()
    assert torch.equal(restore(ranks[:,None]).flatten(),torch.arange(256)), 'Patch order differs from expected block order'

@torch.no_grad()
def _encode_batch(model,processor,images,device):
    b=processor(images=images,return_tensors='pt')
    grid=b['image_grid_thw']
    assert grid.tolist()==[[1,16,16]]*len(images),grid
    captured=[]
    hook=model.blocks[26].register_forward_hook(lambda m,i,o:captured.append(o))
    try:
        model(b['pixel_values'].to(device,dtype=torch.bfloat16),grid_thw=grid.to(device))
    finally:
        hook.remove()
    assert len(captured)==1
    z=captured[0]
    assert z.shape==(len(images)*256,1152),z.shape
    z=torch.stack([restore(t) for t in z.split(256)])
    if not torch.isfinite(z).all(): raise RuntimeError('Nonfinite vision tokens')
    return z.cpu()

@torch.no_grad()
def encode(model,processor,images,device):
    # Frozen A-prime extraction: identical single-image forward shape for
    # every image, regardless of extraction chunk size or inference mode.
    return torch.cat([_encode_batch(model,processor,[im],device) for im in images],dim=0)

def check_pair_order(processor,images):
    batch=processor(images=images,return_tensors='pt')
    assert batch['image_grid_thw'].tolist()==[[1,16,16]]*len(images)
    for i,im in enumerate(images):
        one=processor(images=[im],return_tensors='pt')
        torch.testing.assert_close(batch['pixel_values'][i*256:(i+1)*256],one['pixel_values'],rtol=0,atol=0)
