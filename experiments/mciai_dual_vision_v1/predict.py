"""Image-only deployment interface. Inputs are RGB PIL images, B-mode first."""
import torch
from model import DualVisionHead
from vision_encoder import load_vision,encode,check_processor

class Predictor:
    def __init__(self,model_dir,best_checkpoint,device='cuda'):
        self.device=torch.device(device)
        self.vision,self.processor=load_vision(model_dir,self.device)
        check_processor(self.processor)
        self.head=DualVisionHead().to(self.device).eval()
        ck=torch.load(best_checkpoint,map_location='cpu',weights_only=True)
        self.head.load_state_dict(ck['head'])

    @torch.no_grad()
    def predict(self,bmode,cdfi):
        # No reference annotations or clinical metadata are accepted.
        assert bmode.size==(224,224) and cdfi.size==(224,224)
        z=encode(self.vision,self.processor,[bmode.convert('RGB'),cdfi.convert('RGB')],self.device)
        return self.head(z.unsqueeze(0).to(self.device)).softmax(-1)[0].cpu()
