import importlib.util,json,tempfile,unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('validator',ROOT/'scripts/validate_artifacts.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
class T(unittest.TestCase):
 def test_valid_synthetic_jitter_artifact(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);v.METRICS=root
   case='BraTS2021_SYN'
   banks={'test':{case:{'main_point_idx':0,'points':[{'ijk':[1,2,3]}]}}
   }; manifest={'split':{'test':[case]}}
   v.check_finalized=lambda kind:None;v.locked=lambda:(manifest,banks);v.check_runtime=lambda p:{}
   shifts=[{'label':label,'world_offset_mm':list(offset),'realized_offset_mm':list(offset),'point_ijk':[1,2,3],'perturbation_clipped':False,'shifted_point_outside_original_target':False,'dice':.5,'mask_dice_vs_central':.5,'volume_delta_ml_vs_central':0.}
           for label,offset in v.named_offsets_mm()]
   (root/'prod_jitter_all_records.json').write_text(json.dumps({case:{'jitter_schema_version':1,'point_bank_index':0,'central_point_ijk':[1,2,3],'shifts':shifts,'run_signature':'x'}}))
   (root/'prod_jitter_summary.json').write_text(json.dumps({'n_complete_cases':1,'run_signature':'x','kind':'jitter'}))
   v.check_jitter()
if __name__=='__main__':unittest.main()
