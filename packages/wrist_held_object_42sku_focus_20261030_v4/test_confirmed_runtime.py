"""Control-flow checks; these are not real-video recognition accuracy tests."""
import unittest
from held_selector import CausalHeldVote
from confirmed_runtime import ConfirmedHeldRecognizer
P={'class_id':40,'confidence':.9,'xyxy':[200,100,600,480]}
class Core:
 def __init__(self):self.vote=CausalHeldVote()
 def infer(self,frame,t,closed):
  p=frame if closed else None;s=self.vote.update(t,p,closed)
  if s['class_id'] is not None:s['name']='KeyCleanTool'
  return {'timestamp':t,'instantaneous':p,'stable':s}
class AdapterTests(unittest.TestCase):
 def setUp(self):self.r=ConfirmedHeldRecognizer.__new__(ConfirmedHeldRecognizer);self.r.core=Core();self.r.max_state_age=1.
 def call(self,t,state=None,frame=P):return self.r.update(frame,t,state)
 def closed(self,t):return {'timestamp':t,'gripper_closed':True}
 def test_candidate_is_not_public_sku(self):
  a=self.call(0,self.closed(0));self.assertFalse(a['recognized']);self.assertIsNone(a['sku_id']);self.assertEqual(a['diagnostics']['instantaneous']['class_id'],40)
 def test_confirm_then_open_reset(self):
  self.call(0,self.closed(0));self.call(.1,self.closed(.1));a=self.call(.2,self.closed(.2));self.assertTrue(a['recognized']);self.assertEqual(a['sku_id'],40)
  a=self.call(.3,{'timestamp':.3,'gripper_closed':False});self.assertFalse(a['recognized']);self.assertIsNone(a['sku_id']);self.assertFalse(self.call(.4,self.closed(.4))['recognized'])
 def test_missing_expired_future_states_do_not_emit(self):
  for t,state in [(0,None),(2,{'timestamp':0,'gripper_closed':True}),(3,{'timestamp':4,'gripper_closed':True})]:
   a=self.call(t,state);self.assertFalse(a['recognized']);self.assertFalse(a['state_fresh']);self.assertIsNone(a['sku_id'])
 def test_missing_detection_does_not_reuse_identity(self):
  for t in [0,.1,.2]:self.call(t,self.closed(t))
  a=self.call(.3,self.closed(.3),None);self.assertFalse(a['recognized']);self.assertIsNone(a['sku_id'])
 def test_bad_state_and_nonmonotonic_time_rejected(self):
  with self.assertRaises(ValueError):self.call(0,{'timestamp':0,'gripper_closed':1})
  self.call(1,self.closed(1))
  with self.assertRaises(ValueError):self.call(1,self.closed(1))
if __name__=='__main__':unittest.main()
