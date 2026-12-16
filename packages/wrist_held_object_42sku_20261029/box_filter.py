"""Image-only, class-aware duplicate suppression. Never uses evaluation labels."""
def area(b):return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
def intersection(a,b):return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
def filter_boxes(predictions,config):
 result=[];removed=[]
 for cid in sorted(set(p['class_id'] for p in predictions)):
  rule=config.get('per_class',{}).get(str(cid),config.get('default',{}))
  group=sorted([dict(p) for p in predictions if p['class_id']==cid],key=lambda p:-area(p['xyxy']))
  if rule.get('nearfield_containment') is not None:
   # Near-field fragments share the bottom image boundary. Parent candidates
   # must be broad/tall and reasonably confident; small isolated objects survive.
   width,height=config.get('image_size',[640,480]);clean=[]
   for p in group:
    b=p['xyxy'];a=area(b)
    parent=next((q for q in group if q is not p and q['confidence']>=.5 and q['xyxy'][3]>=height*.98 and b[3]>=height*.98 and q['xyxy'][3]-q['xyxy'][1]>=height*.60 and q['xyxy'][2]-q['xyxy'][0]>=width*.25 and area(q['xyxy'])>=a*1.35 and intersection(b,q['xyxy'])/max(a,1e-9)>=rule['nearfield_containment']),None)
    if parent:removed.append({'prediction':p,'reason':'nearfield_same_class_fragment','parent_candidate':parent})
    else:clean.append(p)
   group=clean
  kept=[]
  for p in group:
   a=area(p['xyxy']);parent=next((q for q in kept if rule.get('containment') is not None and q['confidence']>=rule.get('container_confidence',.5) and area(q['xyxy'])>=a*rule.get('area_ratio',1.35) and intersection(p['xyxy'],q['xyxy'])/max(a,1e-9)>=rule['containment']),None)
   if parent:removed.append({'prediction':p,'reason':'same_class_contained_fragment','kept_parent':parent})
   else:kept.append(p)
  out=[]
  for p in sorted(kept,key=lambda p:-p['confidence']):
   duplicate=next((q for q in out if intersection(p['xyxy'],q['xyxy'])/max(area(p['xyxy'])+area(q['xyxy'])-intersection(p['xyxy'],q['xyxy']),1e-9)>rule.get('nms_iou',1.)),None)
   if duplicate:removed.append({'prediction':p,'reason':'same_class_nms_duplicate','kept_parent':duplicate})
   else:out.append(p)
  result.extend(out)
 return sorted(result,key=lambda p:-p['confidence']),removed
