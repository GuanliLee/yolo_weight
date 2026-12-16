"""Independent 104-SKU + background crop recognizer; no detector/GT dependence."""
import cv2,numpy as np,torch
from torchvision.models import efficientnet_b0
SIZE=256
MEAN=np.array([.485,.456,.406],np.float32)[:,None,None]
STD=np.array([.229,.224,.225],np.float32)[:,None,None]
def crop_image(image,bbox,pad=.025):
 h,w=image.shape[:2];x1,y1,x2,y2=map(float,bbox);px=(x2-x1)*pad;py=(y2-y1)*pad
 return image[max(0,int(y1-py)):min(h,int(y2+py+1)),max(0,int(x1-px)):min(w,int(x2+px+1))]
def preprocess(im,training=False):
 if training:
  # Preserve all packaging; no center crop, rotation or mirroring that removes SKU cues.
  h,w=im.shape[:2];px=int(w*.035);py=int(h*.035)
  im=cv2.copyMakeBorder(im,py,py,px,px,cv2.BORDER_REPLICATE)
  if np.random.random()<.65:
   im=np.clip(im.astype(np.float32)*np.random.uniform(.85,1.15)+np.random.uniform(-8,8),0,255).astype(np.uint8)
 h,w=im.shape[:2];r=SIZE/max(h,w);out=np.full((SIZE,SIZE,3),114,np.uint8);a=cv2.resize(im,(max(1,round(w*r)),max(1,round(h*r))),interpolation=cv2.INTER_LINEAR);y=(SIZE-a.shape[0])//2;x=(SIZE-a.shape[1])//2;out[y:y+a.shape[0],x:x+a.shape[1]]=a
 rgb=cv2.cvtColor(out,cv2.COLOR_BGR2RGB).transpose(2,0,1).astype(np.float32)/255
 return torch.from_numpy((rgb-MEAN)/STD)
def make_model(pretrained=False):
 from torchvision.models import EfficientNet_B0_Weights
 model=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
 model.classifier[1]=torch.nn.Linear(model.classifier[1].in_features,105)
 return model
