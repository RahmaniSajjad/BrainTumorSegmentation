import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path
from src.data import make_manifest as m

class FakeHeader:
    def get_zooms(self): return (1.,1.,1.)
class FakeNii:
    shape=(2,2,2); affine=np.eye(4); header=FakeHeader()
    def get_fdata(self,dtype=None): return np.ones(self.shape,dtype=np.float32)
class TestGeometry(unittest.TestCase):
    @patch('src.data.make_manifest.os.path.isfile',return_value=True)
    @patch('src.data.make_manifest.nib.load',return_value=FakeNii())
    def test_matching_geometry(self,*_):
        g=m.validate_case_geometry('synthetic'); self.assertEqual(g['shape'],[2,2,2])
if __name__=='__main__':unittest.main()
