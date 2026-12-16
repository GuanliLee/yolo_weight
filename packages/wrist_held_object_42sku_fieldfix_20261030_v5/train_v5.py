"""Matched classifier-only trials with balanced replay and correct-teacher distillation."""
import argparse,copy,json,pathlib,time,traceback
import torch
import torch.nn.functional as F
from ultralytics import YOLO
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v5');B=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029')
def write(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
class CorrectTeacherLoss:
 def __init__(self,model,weight,reference_model=None):
  self.native=model.init_criterion();head=model.model[-1];self.weight=weight
  self.teachers={'one2many':copy.deepcopy(head.cv3).eval(),'one2one':copy.deepcopy(head.one2one_cv3).eval()}
  for teacher in self.teachers.values():teacher.requires_grad_(False)
  self.last_kl=0.;self.last_anchors=0;self.reference_model=reference_model
 def __call__(self,preds,batch):
  loss,items=self.native(preds,batch);cid=batch['cls'].reshape(-1).long();indices=batch['batch_idx'].reshape(-1).long();ix=indices.unique();self.last_kl=0.;self.last_anchors=0
  if not ix.numel():return loss,items
  assert all(int((indices==i).sum())==1 for i in ix),'This held-object dataset expects one foreground target per positive image.'
  label_indices=torch.stack([torch.nonzero(indices==i,as_tuple=False)[0,0] for i in ix]);gtcid=cid[label_indices];box=batch['bboxes'][label_indices];lo=box[:,:2]-box[:,2:]/2;hi=box[:,:2]+box[:,2:]/2
  pred=preds[1] if isinstance(preds,tuple) else preds;kl=loss.new_zeros(());ref=None
  if self.reference_model is not None:
   with torch.no_grad():
    ref=self.reference_model(batch['img']);ref=ref[1] if isinstance(ref,tuple) else ref
  for key,teacher in self.teachers.items():
   branch=pred[key];s=branch['scores'][ix]
   with torch.no_grad():
    features=[x[ix].detach() for x in branch['feats']]
    t=ref[key]['scores'][ix] if ref is not None else torch.cat([teacher[j](x).view(ix.numel(),71,-1) for j,x in enumerate(features)],dim=-1);target=t.sigmoid();confidence,identity=target.max(1)
    grid=[]
    for x in features:
     h,w=x.shape[-2:];gy,gx=torch.meshgrid(torch.arange(h,device=x.device,dtype=x.dtype),torch.arange(w,device=x.device,dtype=x.dtype),indexing='ij');grid.append(torch.stack(((gx+.5)/w,(gy+.5)/h),-1).reshape(-1,2))
    points=torch.cat(grid,0);inside=((points[None]>=lo[:,None])&(points[None]<=hi[:,None])).all(-1)
    anchors=inside&(identity==gtcid[:,None])&(confidence>=.10)
    entropy=F.binary_cross_entropy_with_logits(t,target,reduction='none')
   delta=(F.binary_cross_entropy_with_logits(s,target,reduction='none')-entropy).sum(1);kl=kl+(delta*anchors).sum()/anchors.sum().clamp_min(1);self.last_anchors+=int(anchors.sum())
  kl=kl.clamp_min(0)*self.weight
  if ref is not None:
   # Keep late features close to the ORIGINAL model, not a moving teacher.
   for current,original in zip(pred['one2many']['feats'],ref['one2many']['feats']):kl=kl+.05*((current-original.detach()).square().mean()/(original.detach().square().mean()+1e-4))
  self.last_kl=float(kl.detach())
  if loss.ndim==0:loss=loss+kl*len(batch['img'])
  else:loss=loss.clone();loss[1]+=kl*len(batch['img'])
  items=items.clone();items[1]+=kl.detach();return loss,items
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--kd',type=float,required=True);p.add_argument('--epochs',type=int,default=12);p.add_argument('--mode',choices=['head','linear','neck'],default='head');a=p.parse_args();S=R/'runtime'/(a.name+'_status.json')
 def status(**d):write(S,dict(updated_unix=time.time(),**d))
 try:
  assert (R/'dataset_v5/BUILD_COMPLETE.json').exists();assert not (R/'runs'/a.name).exists();torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20)
  y=YOLO(str(pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4/models/wrist_held_object_42sku_focus_20261030_v4_candidate.pt')));assert len(y.names)==71
  def bn_eval(t):
   for m in t.model.modules():
    if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
  def setup(t):
   names=[]
   for name,param in t.model.named_parameters():
    learn=is_trainable(name,a.mode);param.requires_grad_(learn)
    if learn:names.append(name)
   assert names
   optimizer_ids={id(p) for group in t.optimizer.param_groups for p in group['params']}
   assert all(id(p) in optimizer_ids for p in t.model.parameters() if p.requires_grad),'A trainable parameter is absent from the optimizer'
   reference=copy.deepcopy(t.model).eval().requires_grad_(False) if a.mode=='neck' else None
   if reference is not None:reference.criterion=None
   t.model.criterion=CorrectTeacherLoss(t.model,a.kd,reference);bn_eval(t);assert getattr(t.ema.ema,'criterion',None) is None
   audit=dict(initial_weights=str(pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261030_v4/models/wrist_held_object_42sku_focus_20261030_v4_candidate.pt')),trainable_tensors=names,mode=a.mode,mode_description='linear: final class convolutions only; head: classifier branches; neck: classifier branches plus fusion blocks16/19/22 with original-model KL and normalized feature MSE0.05 per scale. All BN running statistics and box branch parameters frozen.',teacher_loss='Bernoulli KL only on anchors inside the labeled held object where original teacher top class equals ground truth and confidence >=0.10; all active positive classes eligible; empty images excluded.',kd_weight=a.kd,epochs=a.epochs,original_71_class_ids=True,selection='Grouped field development plus observed v4 validation and legacy regression. The observed v4 final split is evaluated only after checkpoint freeze; no new untouched field test exists.',negative_sampling='Approximately 12.5% epoch entries; blind field annotation with visual QA plus retained original empties; same data across trials')
   write(t.save_dir/'training_audit.json',audit);status(state='training',epoch=0,epochs=a.epochs)
  def update(t):status(state='training',epoch=t.epoch+1,epochs=a.epochs,metrics={k:float(v) for k,v in t.metrics.items()},last_teacher_kl=t.model.criterion.last_kl,last_teacher_anchors=t.model.criterion.last_anchors)
  y.add_callback('on_train_start',setup);y.add_callback('on_train_batch_start',bn_eval);y.add_callback('on_fit_epoch_end',update)
  y.train(data=str(R/'dataset_v5/data_balanced.yaml'),epochs=a.epochs,imgsz=640,batch=16,device=0,workers=4,optimizer='AdamW',lr0={'head':.0001,'linear':.0003,'neck':.00003}[a.mode],lrf=.1,weight_decay=.0005,warmup_epochs=1.,warmup_bias_lr=0.,amp=False,cache=False,mosaic=0.,mixup=0.,copy_paste=0.,close_mosaic=0,fliplr=0.,flipud=0.,hsv_h=.005,hsv_s=.12,hsv_v=.16,degrees=3.,translate=.03,scale=.08,shear=0.,perspective=0.,seed=20261030,deterministic=True,patience=a.epochs,project=str(R/'runs'),name=a.name,exist_ok=False,save=True,save_period=3,plots=True,max_det=100,iou=.45,rect=False,val=True,freeze=list(range(23)))
  status(state='completed',epoch=a.epochs,epochs=a.epochs,run=str(y.trainer.save_dir))
 except Exception as e:status(state='failed',error=repr(e),traceback=traceback.format_exc());raise
def is_trainable(name,mode):
 classifier=name.startswith('model.23.cv3.') or name.startswith('model.23.one2one_cv3.')
 if mode=='linear':return classifier and name.split('.')[4]=='2'
 return classifier or (mode=='neck' and any(name.startswith('model.'+str(k)+'.') for k in [16,19,22]))
if __name__=='__main__':main()
