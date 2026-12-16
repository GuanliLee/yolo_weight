"""Four class specialists selected by PREDICTED class, never by filename or GT."""
FOCUS={5,47,58,71}
def iou(a,b):
 z=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return z/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-z)
def fuse(student,teacher,config):
 if config.get('method')=='one_to_one':return reconcile(student,teacher,config)
 trusted=[]
 allowed=set(config.get('allowed_predicted_classes',FOCUS))
 for d in teacher:
  if d['class_id'] not in allowed:continue
  p=d.get('confirmation_probability',0);cid=d.get('confirmation_id');margin=d.get('confirmation_margin',0)
  if cid!=d['class_id'] or p<config['confirmation_probability'] or margin<.2:continue
  if d.get('box_quality',0)<config.get('quality_min',.35):continue
  b=d['bbox']
  if (b[3]-b[1])/max(1,b[2]-b[0])<config.get('min_aspect',0):continue
  trusted.append(dict(d,specialist_action='previous_detector_box_confirmed_by_current_classifier'))
 out=[]
 for d in student:
  matches=[t for t in trusted if iou(d['bbox'],t['bbox'])>=.5]
  if d['class_id'] in FOCUS and any(t['class_id']==d['class_id'] for t in matches):continue
  if d['class_id'] in FOCUS and config.get('replace_all_focus'):continue
  if matches and d['class_id'] not in FOCUS and config.get('prefer_specialist') and any(t['confirmation_probability']>=.95 and t['confirmation_probability']>d.get('classifier_probability',1)+.05 for t in matches):continue
  out.append(dict(d))
 for t in trusted:
  overlapping=[d for d in out if iou(t['bbox'],d['bbox'])>=.7]
  if any(d['class_id']==t['class_id'] for d in overlapping):continue
  if any(d['class_id']!=t['class_id'] and d.get('classifier_probability',0)>=.95 for d in overlapping):continue
  out.append(t)
 return out

def routed_fusion(main,extra,teacher,config):
 extra_ids=set(config['extra_predicted_classes']);legacy_ids=set(config['legacy_predicted_classes']);routed=[dict(d) for d in main if d['class_id'] not in extra_ids]+[dict(d,specialist_action='new_detector_class_specialist') for d in extra if d['class_id'] in extra_ids];legacy=[d for d in teacher if d['class_id'] in legacy_ids];return fuse(routed,legacy,config['legacy_config'])

def reconcile(student,teacher,config):
 trusted=[]
 for d in teacher:
  if d['class_id'] not in FOCUS or d.get('confirmation_id')!=d['class_id']:continue
  if d.get('confirmation_probability',0)<config['confirmation_probability'] or d.get('confirmation_margin',0)<.2 or d.get('box_quality',0)<config['quality_min']:continue
  if any(s['class_id'] not in FOCUS and s.get('classifier_probability',0)>=.7 and iou(s['bbox'],d['bbox'])>=config['veto_iou'] for s in student):continue
  trusted.append(dict(d,specialist_action='confirmed_one_to_one_proposal'))
 pairs=[]
 for si,s in enumerate(student):
  if s['class_id'] not in FOCUS:continue
  for ti,t in enumerate(trusted):
   if s['class_id']!=t['class_id']:continue
   ov=iou(s['bbox'],t['bbox'])
   if ov>=config['match_iou']:pairs.append((ov,t['confirmation_probability'],si,ti))
 used_s=set();used_t=set()
 for _,_,si,ti in sorted(pairs,reverse=True):
  if si in used_s or ti in used_t:continue
  used_s.add(si);used_t.add(ti)
 return [dict(s) for i,s in enumerate(student) if i not in used_s]+trusted
