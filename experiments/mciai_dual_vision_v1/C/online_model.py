"""C: same single-image vision path as A-prime, with differentiable LoRA."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from vision_encoder import load_vision, restore, check_processor, check_pair_order
from model import DualVisionHead

class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        if not isinstance(base,nn.Linear):
            raise TypeError(type(base))
        self.base=base.requires_grad_(False)
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=5**0.5)
        self.dropout=nn.Dropout(dropout)
        self.scale=alpha/rank
        self.enabled=True

    def forward(self,x):
        # Preserve the base BF16 computation. Adapter parameters and low-rank
        # computation use FP32 for stable updates; cast residual to base dtype.
        y=self.base(x)
        if not self.enabled:
            return y
        delta=F.linear(F.linear(self.dropout(x.float()),self.lora_A),self.lora_B)
        return y+(delta*self.scale).to(y.dtype)

def install_lora(vision,cfg):
    assert cfg['block_ids']==list(range(15,27))
    assert cfg['modules']==['attn.qkv','attn.proj']
    targets=[]
    for i in cfg['block_ids']:
        attn=vision.blocks[i].attn
        for leaf in ('qkv','proj'):
            base=getattr(attn,leaf)
            setattr(attn,leaf,LoRALinear(base,cfg['rank'],cfg['alpha'],cfg['dropout']))
            targets.append(f'blocks.{i}.attn.{leaf}')
    assert len(targets)==24
    actual={n for n,p in vision.named_parameters() if p.requires_grad}
    expected={f'{n}.lora_{leaf}' for n in targets for leaf in ('A','B')}
    assert actual==expected,(actual-expected,expected-actual)
    return targets

def pixels(processor,images):
    result=[]
    for im in images:
        b=processor(images=[im],return_tensors='pt')
        assert b['image_grid_thw'].tolist()==[[1,16,16]]
        p=b['pixel_values']
        assert p.ndim==2 and p.shape[0]==256 and torch.isfinite(p).all()
        result.append(p.to(dtype=torch.bfloat16))
    return torch.stack(result)

class OnlineModel(nn.Module):
    def __init__(self,head,vision,targets,use_checkpoint=True):
        super().__init__()
        self.head=head
        self.vision=vision
        self.targets=targets
        self.use_checkpoint=use_checkpoint

    def train(self,mode=True):
        # Base remains in the identical evaluation mode used by A-prime.
        # Only LoRA dropout and the classification head change mode.
        super().train(mode)
        self.vision.eval()
        for m in self.vision.modules():
            if isinstance(m,LoRALinear):
                m.dropout.train(mode)
        return self

    def one_image(self,p):
        grid=torch.tensor([[1,16,16]],device=p.device,dtype=torch.long)
        captured=[]
        # Capture pre-merger features without changing native positions or
        # attention. The downstream merger output is discarded.
        hook=self.vision.blocks[26].register_forward_hook(lambda m,i,o:captured.append(o))
        try:
            self.vision(p,grid_thw=grid)
        finally:
            hook.remove()
        assert len(captured)==1
        z=captured[0]
        assert z.shape==(256,1152),z.shape
        return restore(z)

    def tokens(self,x):
        # [B,2,256,patch_dim]; per-image execution exactly matches A-prime.
        assert x.ndim==4 and x.shape[1:3]==(2,256)
        zs=[]
        for p in x.flatten(0,1):
            if self.training and self.use_checkpoint and torch.is_grad_enabled():
                z=checkpoint(self.one_image,p,use_reentrant=False,preserve_rng_state=True)
            else:
                z=self.one_image(p)
            zs.append(z)
        return torch.stack(zs).reshape(len(x),2,256,1152)

    def forward(self,x):
        return self.head(self.tokens(x))

    @torch.no_grad()
    def predict(self,bmode,cdfi,processor):
        if self.training:
            raise RuntimeError('Call eval() before predict')
        assert bmode.size==cdfi.size==(224,224)
        x=pixels(processor,[bmode.convert('RGB'),cdfi.convert('RGB')]).unsqueeze(0)
        return self(x.to(next(self.parameters()).device)).softmax(-1)[0].cpu()

def build_model(model_dir,device,cfg):
    # Caller resets seed immediately before constructing this head, exactly
    # like A-prime. Vision construction and LoRA must not consume RNG first.
    head=DualVisionHead().to(device)
    assert sum(p.numel() for p in head.parameters())==168327
    vision,processor=load_vision(model_dir,device)
    check_processor(processor)
    targets=install_lora(vision,cfg['lora'])
    model=OnlineModel(head,vision,targets,cfg['train']['gradient_checkpointing']).to(device)
    return model,processor

def delta_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}

def load_delta(model,state):
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert set(params)==set(state)
    with torch.no_grad():
        for n,p in params.items():
            assert p.shape==state[n].shape
            p.copy_(state[n])
