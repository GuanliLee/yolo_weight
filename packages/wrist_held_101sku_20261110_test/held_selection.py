"""Geometry-only held-object selector. No task-name or target-class input."""
def select_held(detections,width,height,policy):
 candidates=[]
 for d in detections:
  x1,y1,x2,y2=d['box'];cx=(x1+x2)/(2*width);bottom=y2/height;area=max(0,x2-x1)*max(0,y2-y1)/(width*height)
  if d['confidence']<policy.get('confidence',.25):continue
  if policy.get('enabled',True) and (area<policy['min_area'] or bottom<policy['min_bottom'] or cx<policy['min_center_x'] or cx>policy['max_center_x']):continue
  candidates.append(d)
 return max(candidates,key=lambda d:d['confidence']) if candidates else None
