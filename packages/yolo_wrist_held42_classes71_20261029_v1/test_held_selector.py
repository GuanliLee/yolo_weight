import unittest
from held_selector import select_held,CausalHeldVote
def p(cid=1,b=(200,100,600,480),c=.8):return {'class_id':cid,'xyxy':list(b),'confidence':c}
class HeldSelectionTests(unittest.TestCase):
 def test_foreground_beats_distant_high_confidence_background(self):
  self.assertEqual(select_held([p(2,(10,10,80,80),.99),p(1)],640,480)['class_id'],1)
 def test_no_boxes_or_weak_boxes(self):
  self.assertIsNone(select_held([],640,480));self.assertIsNone(select_held([p(c=.1)],640,480))
 def test_three_consistent_frames_then_missing_is_unconfirmed(self):
  v=CausalHeldVote();v.update(0,p(),True);v.update(.1,p(),True);self.assertEqual(v.update(.2,p(),True)['class_id'],1);self.assertEqual(v.update(.3,None,True)['status'],'unconfirmed')
 def test_open_resets_old_identity(self):
  v=CausalHeldVote();v.update(0,p(),True);v.update(.1,p(),True);v.update(.2,p(),True);self.assertEqual(v.update(.3,None,False)['status'],'inactive');self.assertEqual(v.update(.4,p(),True)['status'],'unconfirmed')
 def test_current_contradiction_does_not_repeat_old_identity(self):
  v=CausalHeldVote();[v.update(i/10,p(),True) for i in range(4)];self.assertEqual(v.update(.4,p(2),True)['status'],'unconfirmed')
 def test_timeout_and_duplicate_timestamp(self):
  v=CausalHeldVote();v.update(0,p(),True);v.update(.1,p(),True);self.assertEqual(v.update(2,p(),True)['status'],'unconfirmed')
  with self.assertRaises(ValueError):v.update(2,p(),True)
 def test_spatial_discontinuity_resets_votes(self):
  v=CausalHeldVote();v.update(0,p(),True);v.update(.1,p(),True);self.assertEqual(v.update(.2,p(b=(0,0,20,20)),True)['status'],'unconfirmed')
if __name__=='__main__':unittest.main()
