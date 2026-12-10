import unittest
from sam21.metrics import aggregate_records
class T(unittest.TestCase):
 def test_ci_fields_include_defined_distance_metrics(self):
  r={'a':{'dice':1,'iou':1,'sensitivity':1,'precision':1,'volume_rel_err':0,'hd95':0,'nsd':1,'failed':False},'b':{'dice':0,'iou':0,'sensitivity':0,'precision':None,'volume_rel_err':1,'hd95':None,'nsd':None,'failed':True}}
  x=aggregate_records(r,n_boot=10)
  self.assertEqual(x['metric_ci95']['precision']['n_defined'],1);self.assertEqual(x['metric_ci95']['failure_rate']['n_total'],2);self.assertEqual(x['metric_ci95']['hd95']['n_total'],2);self.assertEqual(x['metric_ci95']['hd95']['n_defined'],1)
if __name__=='__main__':unittest.main()
