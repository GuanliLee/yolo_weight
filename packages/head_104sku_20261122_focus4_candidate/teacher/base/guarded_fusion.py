"""Image-independent old/new prediction agreement with conservative recovery."""
def overlap(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
FAMILIES=[{9,95},{15,36},{33,37,66,67,68,69,70},{17,6,22,87},{40,41,46},{71,72},{18,59}]
def fuse(base,candidate,config):
 out=[];matched=set()
 for original in base:
  d=dict(original);best=max(enumerate(candidate),key=lambda r:overlap(d['bbox'],r[1]['bbox']),default=None);other=best[1] if best and overlap(d['bbox'],best[1]['bbox'])>=.5 else None
  if other:
   matched.add(best[0]);same=d['class_id']==other['class_id']
   if not same and config.get('relabel') and any({d['class_id'],other['class_id']}<=family for family in FAMILIES) and other.get('classifier_probability',0)>=.98 and other.get('classifier_probability',0)>d.get('classifier_probability',1)+.005 and other.get('detector_class_id')==other['class_id']:
    d['class_id']=other['class_id'];d['fusion_action']='strong_new_identity_agreement'
   if same and config.get('refine_if_quality_gain') and other.get('box_quality',0)>=d.get('box_quality',1)+.15:d['bbox']=other['bbox'];d['fusion_action']='higher_quality_agreed_box'
  elif config.get('remove_unconfirmed_quality_below',0)>d.get('box_quality',1) and d.get('detector_confidence',1)<.85:continue
  out.append(d)
 for j,d in sorted(enumerate(candidate),key=lambda r:-r[1]['confidence']):
  if j in matched or d.get('classifier_probability',0)<.97 or d.get('box_quality',0)<.65 or d.get('detector_confidence',0)<.1:continue
  if any(overlap(d['bbox'],b['bbox'])>=.3 for b in out):continue
  out.append(dict(d,fusion_action='new_strong_nonduplicate_proposal'))
 return out
