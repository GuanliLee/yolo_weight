import argparse,json,pathlib
import cv2
from held_runtime import HeldObjectRecognizer
R=pathlib.Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(description='Recognize the actual object held by a wrist gripper.')
 p.add_argument('source');p.add_argument('--weights',default=str((R/'wrist_held_object_42sku_fieldfix_20261030_v5_candidate.pt') if (R/'wrist_held_object_42sku_fieldfix_20261030_v5_candidate.pt').exists() else (R.parent/'wrist_held_object_42sku_fieldfix_20261030_v5_candidate.pt')))
 p.add_argument('--device',default='cpu');p.add_argument('--output',default='predictions_held_fieldfix_v5')
 p.add_argument('--gripper-state',required=True,choices=['closed','open'])
 a=p.parse_args();im=cv2.imread(a.source)
 if im is None:raise ValueError('Cannot read image: '+a.source)
 model=HeldObjectRecognizer(a.weights,json.loads((R/'sku42.json').read_text()),json.loads((R/'box_filter_config.json').read_text()),a.device)
 expected={int(k):v for k,v in json.loads((R/'classes.json').read_text()).items()}
 if model.model.names!=expected or model.model.task!='detect':raise RuntimeError('Weight class mapping or task does not match this package')
 result=model.infer(im,0.,a.gripper_state=='closed');result['input_gripper_state']=a.gripper_state
 result['scope']='single-frame candidate; temporal confirmation requires successive frames'
 dest=pathlib.Path(a.output);dest.mkdir(parents=True,exist_ok=True)
 (dest/'prediction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 q=result['instantaneous']
 if q:
  x1,y1,x2,y2=map(int,q['xyxy']);cv2.rectangle(im,(x1,y1),(x2,y2),(255,220,0),2)
  cv2.putText(im,q['name']+' '+format(q['confidence'],'.2f'),(max(0,x1),max(22,y1)),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,220,0),2)
 cv2.imwrite(str(dest/'prediction.jpg'),im);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
