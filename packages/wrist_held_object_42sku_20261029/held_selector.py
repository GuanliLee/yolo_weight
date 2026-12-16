"""Fixed image-only foreground selection, shared by baseline and tuned models.
No reference box, expected SKU, task label or future frame is used here.
"""
def overlap(a,b):return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
def area(b):return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
def select_held(predictions,width,height,confidence=.25):
 roi=[.20*width,.55*height,.85*width,height];anchor=(.525*width,.84*height);ranked=[]
 for p in predictions:
  if p['confidence']<confidence:continue
  b=p['xyxy'];a=area(b);inter=overlap(b,roi)
  if a<=0 or b[3]<.70*height or inter/max(1.,min(a,area(roi)))<.40:continue
  roi_cover=inter/area(roi);anchor_in=float(b[0]<=anchor[0]<=b[2] and b[1]<=anchor[1]<=b[3]);score=.55*p['confidence']+.30*roi_cover+.15*anchor_in
  ranked.append({**p,'held_selection_score':score})
 return max(ranked,key=lambda x:x['held_selection_score']) if ranked else None

class CausalHeldVote:
 """Optional runtime smoothing; external state only gates/reset, never supplies a SKU."""
 def __init__(self,window_seconds=.8,min_votes=3):self.window=window_seconds;self.min_votes=min_votes;self.history=[];self.last_timestamp=None
 def update(self,timestamp,prediction,holding_expected):
  if self.last_timestamp is not None and timestamp<=self.last_timestamp:raise ValueError('Each frame must have a strictly increasing timestamp')
  self.last_timestamp=timestamp
  if not holding_expected:self.history=[];return {'status':'inactive','class_id':None}
  self.history=[(t,p) for t,p in self.history if timestamp-self.window<=t<=timestamp]
  previous=next((p for _,p in reversed(self.history) if p),None)
  if prediction and previous and 'xyxy' in prediction and 'xyxy' in previous:
   inter=overlap(prediction['xyxy'],previous['xyxy']);union=area(prediction['xyxy'])+area(previous['xyxy'])-inter
   if inter/max(1.,union)<.1:self.history=[]
  self.history.append((timestamp,prediction));votes={}
  # Never present an old vote as a current recognition after a missing detection.
  if prediction is None:return {'status':'unconfirmed','class_id':None}
  for _,p in self.history:
   if p:votes[p['class_id']]=votes.get(p['class_id'],0)+1
  if not votes:return {'status':'unconfirmed','class_id':None}
  cid,n=max(votes.items(),key=lambda x:x[1]);valid=sum(votes.values())
  if cid!=prediction['class_id'] or n<self.min_votes or n/max(1,len(self.history))<.7:return {'status':'unconfirmed','class_id':None}
  return {'status':'recognized','class_id':cid,'votes':n,'valid_votes':valid}
