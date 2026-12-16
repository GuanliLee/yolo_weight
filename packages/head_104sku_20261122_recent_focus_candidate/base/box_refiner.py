"""Prediction-box quality and coordinate refinement from RGB context + proposal mask."""
import cv2,numpy as np,torch
from torch import nn
from torchvision.models import efficientnet_b0
MEAN=np.array([.485,.456,.406],np.float32)[:,None,None];STD=np.array([.229,.224,.225],np.float32)[:,None,None]
def transform(im,box,augment=False):
 h,w=im.shape[:2];x1,y1,x2,y2=box;pw=max(2,x2-x1);ph=max(2,y2-y1);left=max(0,int(x1-.4*pw));right=min(w,int(x2+.4*pw+1));top=max(0,int(y1-.4*ph));bottom=min(h,int(y2+.4*ph+1));crop=im[top:bottom,left:right].copy();mask=np.zeros(crop.shape[:2],np.float32);mask[max(0,int(y1-top)):min(bottom-top,int(y2-top+1)),max(0,int(x1-left)):min(right-left,int(x2-left+1))]=1
 if augment:crop=np.clip(crop.astype(np.float32)*np.random.uniform(.87,1.13)+np.random.uniform(-6,6),0,255).astype(np.uint8)
 ch,cw=crop.shape[:2];r=256/max(ch,cw);nh=max(1,round(ch*r));nw=max(1,round(cw*r));a=cv2.resize(crop,(nw,nh));b=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST);out=np.full((256,256,3),114,np.uint8);mk=np.zeros((256,256),np.float32);oy=(256-nh)//2;ox=(256-nw)//2;out[oy:oy+nh,ox:ox+nw]=a;mk[oy:oy+nh,ox:ox+nw]=b;rgb=cv2.cvtColor(out,cv2.COLOR_BGR2RGB).transpose(2,0,1).astype(np.float32)/255;return torch.from_numpy(np.concatenate([(rgb-MEAN)/STD,mk[None]],axis=0))
class BoxRefiner(nn.Module):
 def __init__(self,initial=None):
  super().__init__();net=efficientnet_b0(weights=None)
  if initial:
   state=torch.load(initial,map_location='cpu',weights_only=False)['state_dict'];net.load_state_dict({k:v for k,v in state.items() if not k.startswith('classifier.')},strict=False)
  original=net.features[0][0];conv=nn.Conv2d(4,original.out_channels,original.kernel_size,original.stride,original.padding,bias=False)
  with torch.no_grad():conv.weight[:,:3].copy_(original.weight);conv.weight[:,3:].zero_()
  net.features[0][0]=conv;self.features=net.features;self.pool=nn.AdaptiveAvgPool2d(1);self.output=nn.Sequential(nn.Dropout(.15),nn.Linear(1280,256),nn.SiLU(),nn.Linear(256,5))
  nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
 def forward(self,x):
  z=self.output(self.pool(self.features(x)).flatten(1));return z[:,0].sigmoid(),z[:,1:].tanh()*.6
def predict_boxes(model,im,boxes,device='cuda:0'):
 out=[];h,w=im.shape[:2]
 for i in range(0,len(boxes),128):
  batch=boxes[i:i+128]
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):quality,delta=model(torch.stack([transform(im,b) for b in batch]).to(device))
  for b,q,d in zip(batch,quality.float().cpu().tolist(),delta.float().cpu().tolist()):
   pw=b[2]-b[0];ph=b[3]-b[1];ref=[max(0,min(w,b[0]+d[0]*pw)),max(0,min(h,b[1]+d[1]*ph)),max(0,min(w,b[2]+d[2]*pw)),max(0,min(h,b[3]+d[3]*ph))];out.append(dict(box_quality=q,refined_bbox=ref if ref[2]-ref[0]>=3 and ref[3]-ref[1]>=3 else b))
 return out
