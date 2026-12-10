import unittest
import numpy as np
from sam21.metrics import full_metrics, aggregate_records

class TestMetricsContract(unittest.TestCase):
    def test_failure_is_zero_overlap_not_perfect(self):
        gt=np.zeros((3,3,3),bool);gt[1,1,1]=True
        got=full_metrics(None,gt,True)
        self.assertEqual(got['dice'],0.0);self.assertEqual(got['iou'],0.0)
        self.assertEqual(got['sensitivity'],0.0);self.assertEqual(got['volume_rel_err'],1.0)
    def test_aggregate_keeps_defined_counts(self):
        rows={'a':{'dice':1.,'iou':1.,'sensitivity':1.,'precision':1.,'volume_rel_err':0.,'failed':False},
              'b':{'dice':0.,'iou':0.,'sensitivity':0.,'precision':None,'volume_rel_err':1.,'failed':True}}
        out=aggregate_records(rows,n_boot=20)
        self.assertEqual(out['n_failure'],1)
        self.assertEqual(out['all_cases_including_failures']['iou']['n_defined'],2)
if __name__=='__main__':unittest.main()
