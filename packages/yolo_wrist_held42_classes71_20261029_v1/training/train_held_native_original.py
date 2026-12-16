"""Held-only adaptation with native Ultralytics losses and unfrozen geometry/backbone."""
import argparse,json,os,pathlib,time,traceback
import torch
from ultralytics import YOLO
R=pathlib.Path('/home/liguanli/wrist42_held_20261029');OLD=pathlib.Path('/home/liguanli/wrist42_training_round3_20261028');ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=24);ap.add_argument('--name',default='held_native_v1');ap.add_argument('--lr',type=float,default=.0002);a=ap.parse_args();status=R/'runtime'/f'{a.name}_status.json'
def write(d):
 p=status.with_suffix('.tmp');p.write_text(json.dumps({**d,'updated_unix':time.time()},indent=2));p.replace(status)
assert os.environ.get('GPU_SCHEDULER_RESERVATION_ID')=='r-3e1fb73b';assert torch.cuda.is_available();torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20);dataset=R/'dataset_v1';assert (dataset/'BUILD_COMPLETE.json').exists();assert (dataset/'VISUAL_QA.json').exists();y=YOLO(str(OLD/'models/wrist71_sku42_round3_recommended.pt'))
def setup(t):
 # Trainer reconstructs the native model; never import previous partial-label trainers/loss.
 t.model.criterion=t.model.init_criterion();n=sum(p.numel() for p in t.model.parameters() if p.requires_grad);assert n>1000000;criterion=type(t.model.criterion).__module__+'.'+type(t.model.criterion).__name__;assert criterion.startswith('ultralytics.'),criterion
 (t.save_dir/'native_training_audit.json').write_text(json.dumps({'criterion':criterion,'trainable_parameters':n,'all_geometry_and_backbone_trainable':True,'task':'held object only; background products are negatives; no expected SKU input','holdout_used_for_training':False},indent=2));write({'state':'training','epoch':0,'epochs':a.epochs,'run':str(t.save_dir),'trainable_parameters':n,'criterion':criterion})
def update(t):write({'state':'training','epoch':t.epoch+1,'epochs':t.epochs,'run':str(t.save_dir),'metrics':{k:float(v) for k,v in t.metrics.items()}})
y.add_callback('on_train_start',setup);y.add_callback('on_fit_epoch_end',update)
try:
 y.train(data=str(dataset/'data_balanced.yaml'),epochs=a.epochs,imgsz=640,batch=24,device=0,workers=4,optimizer='AdamW',lr0=a.lr,lrf=.1,weight_decay=.0005,warmup_epochs=1.,warmup_bias_lr=0.,amp=True,cache=False,mosaic=0.,mixup=0.,copy_paste=0.,close_mosaic=0,fliplr=0.,flipud=0.,hsv_h=.005,hsv_s=.15,hsv_v=.15,degrees=3.,translate=.03,scale=.10,shear=0.,perspective=0.,seed=20261029,deterministic=True,patience=a.epochs,project=str(R/'runs'),name=a.name,exist_ok=False,save=True,save_period=4,plots=True,max_det=100,iou=.45,rect=False,val=True,freeze=None)
 write({'state':'completed','run':str(y.trainer.save_dir),'best':str(y.trainer.best),'last':str(y.trainer.last),'epochs':a.epochs})
except Exception as e:
 write({'state':'failed','error':repr(e),'traceback':traceback.format_exc()});raise
