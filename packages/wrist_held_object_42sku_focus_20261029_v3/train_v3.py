"""Frozen geometry/backbone; richer classifier adaptation and non-focus distillation."""
import copy,json,pathlib,time,traceback
import torch
import torch.nn.functional as F
from ultralytics import YOLO
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v3')
B=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029')
FOCUS={2,10,39,40,41,44,48,49};S=R/'runtime/training_status.json'
def status(**d):
 p=S.with_suffix('.tmp');p.write_text(json.dumps(dict(updated_unix=time.time(),**d),indent=2));p.replace(S)

class ReplayTeacherLoss:
 def __init__(self,model):
  self.native=model.init_criterion();head=model.model[-1]
  self.teachers={'one2many':copy.deepcopy(head.cv3).eval(),'one2one':copy.deepcopy(head.one2one_cv3).eval()}
  for teacher in self.teachers.values():teacher.requires_grad_(False)
  self.weight=.2;self.last_kl=0.
 def __call__(self,preds,batch):
  loss,items=self.native(preds,batch)
  # Old-class positive images supply preservation targets. New focus positives
  # and all empty images remain free to correct baseline errors using native GT loss.
  cid=batch['cls'].reshape(-1).long();indices=batch['batch_idx'].reshape(-1).long()
  mask=torch.ones_like(cid,dtype=torch.bool)
  for c in FOCUS:mask &= cid!=c
  ix=indices[mask].unique()
  if ix.numel()==0:return loss,items
  pred=preds[1] if isinstance(preds,tuple) else preds;kl=loss.new_zeros(())
  for key,teacher in self.teachers.items():
   branch=pred[key];s=branch['scores'][ix]
   with torch.no_grad():
    features=[x[ix].detach() for x in branch['feats']]
    t=torch.cat([teacher[j](x).view(ix.numel(),71,-1) for j,x in enumerate(features)],dim=-1)
    target=t.sigmoid();anchors=target.max(1).values>.05
    entropy=F.binary_cross_entropy_with_logits(t,target,reduction='none')
   delta=(F.binary_cross_entropy_with_logits(s,target,reduction='none')-entropy).sum(1)
   kl=kl+(delta*anchors).sum()/anchors.sum().clamp_min(1)
  kl=kl.clamp_min(0)*self.weight;self.last_kl=float(kl.detach())
  if loss.ndim==0:loss=loss+kl*len(batch['img'])
  else:loss=loss.clone();loss[1]=loss[1]+kl*len(batch['img'])
  items=items.clone();items[1]+=kl.detach()
  return loss,items

def main():
 assert (R/'dataset_v3/BUILD_COMPLETE.json').exists()
 assert not (R/'runs/held_focus_v3_head_kd_e16').exists()
 torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20)
 y=YOLO(str(B/'models/wrist71_held42_native_v1.pt'));assert len(y.names)==71
 def bn_eval(t):
  for m in t.model.modules():
   if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
 def setup(t):
  names=[]
  for name,p in t.model.named_parameters():
   learn=name.startswith('model.23.cv3.') or name.startswith('model.23.one2one_cv3.')
   p.requires_grad_(learn)
   if learn:names.append(name)
  assert len(names)>12
  t.model.criterion=ReplayTeacherLoss(t.model);bn_eval(t)
  # EMA is created before this callback. Keep it free of custom objects so all
  # exported weights load in stock Ultralytics without this training source.
  assert getattr(t.ema.ema,'criterion',None) is None
  audit=dict(initial_weights=str(B/'models/wrist71_held42_native_v1.pt'),trainable_tensors=names,
   mode='Classifier branches only; frozen backbone, geometry and BN running statistics',
   loss='Native E2E detection loss plus 0.2 Bernoulli KL to baseline classifier on non-focus positive training images',
   distillation_excludes_empty_and_focus_positive_images=True,original_71_class_ids=True,
   fresh_test_used_for_training_or_selection=False,epochs=16,validation_only_checkpoint_selection=True)
  (t.save_dir/'training_audit.json').write_text(json.dumps(audit,indent=2));status(state='training',epoch=0,epochs=16)
 def update(t):status(state='training',epoch=t.epoch+1,epochs=16,metrics={k:float(v) for k,v in t.metrics.items()},last_teacher_kl=t.model.criterion.last_kl)
 y.add_callback('on_train_start',setup);y.add_callback('on_train_batch_start',bn_eval);y.add_callback('on_fit_epoch_end',update)
 y.train(data=str(R/'dataset_v3/data_balanced.yaml'),epochs=16,imgsz=640,batch=16,device=0,workers=4,
  optimizer='AdamW',lr0=.0002,lrf=.1,weight_decay=.0005,warmup_epochs=1.,warmup_bias_lr=0.,amp=False,
  cache=False,mosaic=0.,mixup=0.,copy_paste=0.,close_mosaic=0,fliplr=0.,flipud=0.,
  hsv_h=.005,hsv_s=.12,hsv_v=.12,degrees=3.,translate=.03,scale=.08,shear=0.,perspective=0.,
  seed=20261029,deterministic=True,patience=16,project=str(R/'runs'),name='held_focus_v3_head_kd_e16',
  exist_ok=False,save=True,save_period=4,plots=True,max_det=100,iou=.45,rect=False,val=True,freeze=list(range(23)))
 status(state='completed',epoch=16,epochs=16,run=str(y.trainer.save_dir))
if __name__=='__main__':
 try:main()
 except Exception as e:status(state='failed',error=repr(e),traceback=traceback.format_exc());raise
