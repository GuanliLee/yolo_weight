"""Application-facing adapter: emit SKU only after causal temporal confirmation."""
import math
from held_runtime import HeldObjectRecognizer
class ConfirmedHeldRecognizer:
 def __init__(self,weights,sku_mapping,filter_config,device='cpu',max_state_age=1.0):
  if isinstance(max_state_age,bool) or not isinstance(max_state_age,(float,int)) or not math.isfinite(max_state_age) or max_state_age<=0:raise ValueError('max_state_age must be finite and positive')
  self.core=HeldObjectRecognizer(weights,sku_mapping,filter_config,device);self.max_state_age=max_state_age
  if self.core.model.task!='detect' or len(self.core.model.names)!=71 or any(self.core.model.names.get(cid)!=name for cid,name in self.core.names.items()):raise ValueError('Weight must preserve the original 71-class mapping and active SKU names')
 def update(self,frame,timestamp,state):
  if isinstance(timestamp,bool) or not isinstance(timestamp,(float,int)) or not math.isfinite(timestamp):raise ValueError('Frame timestamp must be finite')
  fresh=False;closed=False;reason='missing'
  if state is not None:
   st=state.get('timestamp');value=state.get('gripper_closed')
   if isinstance(st,bool) or not isinstance(st,(float,int)) or not math.isfinite(st):raise ValueError('State timestamp must be finite seconds in the frame clock')
   if not isinstance(value,bool):raise ValueError('gripper_closed must be an actual boolean')
   if st>timestamp:reason='future_state'
   elif timestamp-st>self.max_state_age:reason='expired'
   else:fresh=True;closed=value;reason='fresh'
  raw=self.core.infer(frame,timestamp,fresh and closed);stable=raw['stable'];recognized=bool(fresh and closed and stable['status']=='recognized' and stable['class_id'] is not None)
  return dict(timestamp=timestamp,recognized=recognized,sku_id=stable['class_id'] if recognized else None,sku_name=stable.get('name') if recognized else None,status='recognized' if recognized else stable['status'],state_fresh=fresh,state_status=reason,gripper_closed=closed if fresh else None,diagnostics=raw)
