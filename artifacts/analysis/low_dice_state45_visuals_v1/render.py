import json
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];D=Path(__file__).resolve().parent;STATES=('state3','state4','state5');ROWS=('GT',)+STATES;VIEWS=(('axial',2),('coronal',1),('sagittal',0));CROP=160
def plane(a,p,axis):
 i,j,k=map(int,p)
 if axis==2:return a[:,:,k].T,(i,j)
 if axis==1:return a[:,j,:].T,(i,k)
 return a[i,:,:].T,(j,k)
def crop(a,p):
 h=CROP//2;x,y=p;x0=max(0,x-h);x1=min(a.shape[1],x+h);y0=max(0,y-h);y1=min(a.shape[0],y+h);return a[y0:y1,x0:x1],(x0,y0)
def main():
 sel=json.load(open(D/'selection.json'));index=[]
 for case in sel['cases']:
  cd=D/'masks'/case;r=json.load(open(cd/'record.json'));p=r['point_ijk'];fl=nib.load(str(ROOT/'data/brats2021'/case/f'{case}_flair.nii.gz')).get_fdata(dtype=np.float32) if (ROOT/'data/brats2021'/case/f'{case}_flair.nii.gz').exists() else nib.load(str(ROOT/'data'/case/f'{case}_flair.nii.gz')).get_fdata(dtype=np.float32)
  lo,hi=np.percentile(fl[np.isfinite(fl)],[1,99]);fig,axs=plt.subplots(4,3,figsize=(12,16),constrained_layout=True)
  for ri,s in enumerate(ROWS):
   mk=nib.load(str(cd/('gt_component.nii.gz' if s=='GT' else f'{s}_mask.nii.gz'))).get_fdata()>0
   for ci,(v,axis) in enumerate(VIEWS):
    bg,q=plane(fl,p,axis);ma,_=plane(mk,p,axis);bg,o=crop(bg,q);ma,_=crop(ma.astype(np.uint8),q);ax=axs[ri,ci];ax.imshow(bg,cmap='gray',vmin=lo,vmax=hi,origin='lower')
    if ma.any():ax.contour(ma,levels=[.5],colors=['#ff3030'] if s!='GT' else ['#35d05b'],linewidths=1.2)
    ax.plot(q[0]-o[0],q[1]-o[1],'+',color='#ffd400',markersize=8,markeredgewidth=1.2);ax.set_xticks([]);ax.set_yticks([])
    if ri==0:ax.set_title(v)
    if ci==0:ax.set_ylabel(s)
  fig.suptitle(f'{case} | green: GT, red: prediction, yellow +: prompt');fn=f'{case}.png';fig.savefig(D/'visualizations'/fn,dpi=150);plt.close(fig);index.append({'case_id':case,'file':fn,'point_ijk':p,'dice':{s:r['states'][s]['metrics']['dice'] for s in STATES}})
 (D/'visualizations'/'index.json').write_text(json.dumps({'kind':'low_dice_state45_visuals_v1','n_cases':len(index),'images':index},indent=2));print(f'LOW-DICE RENDER PASS images={len(index)}')
if __name__=='__main__':main()
