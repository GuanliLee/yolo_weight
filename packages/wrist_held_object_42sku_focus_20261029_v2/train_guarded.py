"""Keep the baseline feature extractor, geometry and non-focus class rows fixed."""
import json,pathlib,time,traceback
import torch
from ultralytics import YOLO
R=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2')
B=pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029')
FOCUS=[2,10,39,40,41,44,48,49]
S=R/'runtime/guarded_training_status.json'
def status(**d):
 p=S.with_suffix('.tmp');p.write_text(json.dumps(dict(updated_unix=time.time(),**d),indent=2));p.replace(S)
def main():
 torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.12)
 assert not (R/'runs/held_focus_guarded_e12').exists()
 y=YOLO(str(B/'models/wrist71_held42_native_v1.pt'))
 locks=[];hooks=[];names=[]
 def bn_eval(t):
  for m in t.model.modules():
   if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
 def setup(t):
  for p in t.model.parameters():p.requires_grad_(False)
  for name,m in t.model.named_modules():
   if isinstance(m,torch.nn.Conv2d) and m.out_channels==71 and m.kernel_size==(1,1):
    for suffix,p in [('weight',m.weight),('bias',m.bias)]:
     p.requires_grad_(True);mask=torch.zeros_like(p);mask[FOCUS]=1
     hooks.append(p.register_hook(lambda grad,mask=mask:grad*mask))
     frozen=[i for i in range(71) if i not in FOCUS]
     locks.append((p,frozen,p.detach()[frozen].clone()));names.append(name+'.'+suffix)
  assert len(names)==12
  def restore(opt,args,kwargs):
   with torch.no_grad():
    for p,idx,value in locks:p[idx]=value
  hooks.append(t.optimizer.register_step_post_hook(restore))
  t.model.criterion=t.model.init_criterion();bn_eval(t)
  (t.save_dir/'training_audit.json').write_text(json.dumps(dict(
   training_mode='Only final classifier rows for eight focus IDs; backbone, box branch, BN stats and other class rows frozen',
   trainable_tensors=names,focus_ids=FOCUS,criterion=type(t.model.criterion).__module__+'.'+type(t.model.criterion).__name__,
   final_export='Restore all non-focus state exactly from baseline before evaluation',
   initial_weights=str(B/'models/wrist71_held42_native_v1.pt'),training_unique_images=1611,
   note='Previous holdout observed; subsequent use is regression only, no fresh independent test'),indent=2))
  status(state='training',epoch=0,epochs=12)
 def update(t):status(state='training',epoch=t.epoch+1,epochs=12,metrics={k:float(v) for k,v in t.metrics.items()})
 y.add_callback('on_train_start',setup);y.add_callback('on_train_batch_start',bn_eval);y.add_callback('on_fit_epoch_end',update)
 y.train(data=str(R/'dataset_v2/data_balanced.yaml'),epochs=12,imgsz=640,batch=16,device=0,workers=4,
  optimizer='AdamW',lr0=.0005,lrf=.1,weight_decay=.0005,warmup_epochs=1.,warmup_bias_lr=0.,amp=False,
  cache=False,mosaic=0.,mixup=0.,copy_paste=0.,close_mosaic=0,fliplr=0.,flipud=0.,
  hsv_h=.005,hsv_s=.15,hsv_v=.15,degrees=3.,translate=.03,scale=.10,shear=0.,perspective=0.,
  seed=20261029,deterministic=True,patience=12,project=str(R/'runs'),name='held_focus_guarded_e12',
  exist_ok=False,save=True,save_period=3,plots=True,max_det=100,iou=.45,rect=False,val=True,freeze=list(range(23)))
 status(state='completed',epoch=12,epochs=12,run=str(y.trainer.save_dir))
if __name__=='__main__':
 try:main()
 except Exception as e:status(state='failed',error=repr(e),traceback=traceback.format_exc());raise
