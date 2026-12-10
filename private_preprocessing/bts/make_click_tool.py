"""Stage 2b: build a browser tool for locating biopsy markers.

The biopsy targets exist only as pen marks on a photographed film print. The
slice is known exactly (printed IMA number -> k = IMA - 1), but the in-plane
position has to come from the photo. Automatic ink detection fails: the marks
are dark ink on dark film under poor lighting, with too little colour saturation
to separate from the anatomy.

So this generates a self-contained HTML page: film panel on the left with the
pen mark visible, rendered MRI slice on the right. Clicking the film maps
through the fitted registration onto the MRI; clicking the MRI overrides
directly. The registration is only a seed -- the operator's confirmation on the
MRI is what gets recorded, so registration residual does not become label error.

Usage:
    python -m bts.make_click_tool config/sub-01_biopsy.json derivatives/click
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os

import nibabel as nib
import numpy as np
from PIL import Image

from bts.film_register import register
from bts.orient import detect, forward, inverse_spec

TISSUE_COLORS = {
    "tumor_core": "#c92a2a", "necrosis": "#f59f00", "infiltrative_edema": "#e8590c",
    "reactive_edema": "#ae3ec9", "normal": "#2b8a3e",
}


def _png_b64(arr: np.ndarray, is_gray: bool = True) -> str:
    if is_gray:
        lo, hi = np.percentile(arr[np.isfinite(arr)], [1, 99.5])
        a = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
        img = Image.fromarray((a * 255).astype(np.uint8))
    else:
        img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build(config_path: str, out_dir: str, root: str = ".") -> str:
    with open(config_path) as fh:
        cfg = json.load(fh)

    photo = Image.open(os.path.join(root, cfg["photo"])).convert("L")
    photo_rgb = Image.open(os.path.join(root, cfg["photo"])).convert("RGB")
    ref = nib.load(os.path.join(root, cfg["reference"]))
    vol = ref.get_fdata()
    gx, gy = cfg["panel_grid"]["x"], cfg["panel_grid"]["y"]

    # Detect the film's display convention before anything else: a wrong
    # orientation puts every marker in the opposite hemisphere, and the head
    # outline is too symmetric for the registration below to catch it.
    boxes = [(gx[m["panel"][0]], gy[m["panel"][1]],
              gx[m["panel"][0] + 1], gy[m["panel"][1] + 1]) for m in cfg["markers"]]
    panels_gray = [np.array(photo.crop(b), float) for b in boxes]
    raw_slices = [vol[:, :, m["ima"] - 1] for m in cfg["markers"]]
    orient_name, orient_info = detect(panels_gray, raw_slices)
    fwd = forward(orient_name)
    print(f"display orientation: {orient_name}  "
          f"(unanimous={orient_info['unanimous']}, "
          f"margin over {orient_info['runner_up']}={orient_info['margin_over_runner_up']:.1%})")
    if not orient_info["unanimous"]:
        print("  ! panels disagree on orientation -- check the QC figure before clicking")

    entries = []
    for m, box, panel_gray in zip(cfg["markers"], boxes, panels_gray):
        panel_rgb = np.array(photo_rgb.crop(box))
        k = m["ima"] - 1
        sl = fwd(vol[:, :, k])

        T = register(panel_gray, sl, downsample=4)
        a, b, cc, d, e, f = T["q"]
        M = np.array([[a, b], [d, e]], float)
        Minv = np.linalg.inv(M)

        entries.append({
            "id": m["id"], "label": m["label"], "ima": m["ima"], "k": k,
            "film_png": _png_b64(panel_rgb, is_gray=False),
            "mri_png": _png_b64(sl),
            "film_w": int(panel_rgb.shape[1]), "film_h": int(panel_rgb.shape[0]),
            "mri_w": int(sl.shape[1]), "mri_h": int(sl.shape[0]),
            "ds": T["downsample"],
            "Minv": [[float(Minv[0, 0]), float(Minv[0, 1])],
                     [float(Minv[1, 0]), float(Minv[1, 1])]],
            "t": [float(cc), float(f)],
            "mi": round(T["mi"], 3), "overlap": round(T["overlap"], 3),
            "color": TISSUE_COLORS.get(m["label"], "#1971c2"),
        })

    os.makedirs(out_dir, exist_ok=True)
    out_html = os.path.join(out_dir, f"{cfg['subject']}_click.html")
    with open(out_html, "w") as fh:
        fh.write(_html(cfg, entries, list(vol.shape), orient_name, orient_info))
    with open(os.path.join(out_dir, f"{cfg['subject']}_orientation.json"), "w") as fh:
        json.dump({"orientation": orient_name, **orient_info}, fh, indent=2)
    print(f"wrote {out_html}")
    for e in entries:
        print(f"   marker {e['id']:>2} {e['label']:<20} IMA {e['ima']} k={e['k']}  "
              f"MI={e['mi']} overlap={e['overlap']}")
    return out_html


def _html(cfg, entries, vol_shape, orient_name, orient_info) -> str:
    data = json.dumps(entries)
    meta = json.dumps({"subject": cfg["subject"], "vol_shape": vol_shape,
                       "reference": cfg["reference"],
                       "label_codes": cfg["label_codes"],
                       "orientation": orient_name,
                       "orientation_inverse": inverse_spec(orient_name),
                       "orientation_unanimous": orient_info["unanimous"]})
    return """<!doctype html>
<html><head><meta charset="utf-8"><title>Biopsy marker localisation</title>
<style>
 body{font:14px system-ui,sans-serif;margin:20px;background:#12141a;color:#e6e8ee}
 h1{font-size:19px;margin:0 0 4px}
 .sub{color:#9aa3b2;margin-bottom:18px}
 .row{display:flex;gap:16px;align-items:flex-start;margin:22px 0;padding:14px;
      background:#1a1d26;border-radius:10px;border:1px solid #262b38}
 .pane{position:relative}
 canvas{border:1px solid #333a4a;border-radius:5px;cursor:crosshair;display:block;
        image-rendering:pixelated}
 .tag{font-weight:700;padding:3px 9px;border-radius:5px;color:#fff;display:inline-block}
 .info{min-width:250px}
 .k{color:#9aa3b2;font-size:12px;line-height:1.7}
 .val{font-family:ui-monospace,monospace;color:#7ee0a1}
 button{background:#2f6feb;color:#fff;border:0;padding:8px 15px;border-radius:6px;
        cursor:pointer;font-size:13px;margin-right:8px}
 button.sec{background:#39404f}
 textarea{width:100%;height:190px;background:#0d0f14;color:#7ee0a1;border:1px solid #262b38;
          border-radius:6px;font-family:ui-monospace,monospace;font-size:12px;padding:10px}
 .warn{color:#f0a848}
</style></head><body>
<h1>Biopsy marker localisation &mdash; <span id="subj"></span></h1>
<div class="sub">Click the pen mark on the <b>film</b> (left). The crosshair is mapped onto the
<b>MRI</b> (right) through the fitted registration &mdash; then click the MRI to correct it.
<span class="warn">What is recorded is the MRI click</span>, so registration residual (&plusmn;2&ndash;4&nbsp;voxels)
does not become label error.<br>
Display orientation detected as <b><span id="ori"></span></b> &mdash; check that a distinctive
asymmetric landmark (ventricle horn, the lesion itself) is on the <i>same side</i> in both images
before you trust any click.</div>
<div id="rows"></div>
<div style="margin:18px 0">
 <button onclick="dl()">Download JSON</button>
 <button class="sec" onclick="cp()">Copy</button>
 <button class="sec" onclick="reset()">Reset all</button>
</div>
<textarea id="out" readonly></textarea>
<script>
const E = __DATA__, META = __META__;
const picks = {};
document.getElementById('subj').textContent = META.subject;
document.getElementById('ori').textContent = META.orientation +
  (META.orientation_unanimous ? ' (unanimous across panels)' : ' (PANELS DISAGREE - verify)');

function draw(e, idx){
  const fc = document.getElementById('f'+idx), mc = document.getElementById('m'+idx);
  const fx = fc.getContext('2d'), mx = mc.getContext('2d');
  fx.drawImage(e._fimg,0,0); mx.drawImage(e._mimg,0,0);
  const p = picks[e.id];
  if(!p) return;
  for(const [ctx,pt,scale] of [[fx,p.film,1],[mx,p.mri,1]]){
    if(!pt) continue;
    ctx.strokeStyle=e.color; ctx.lineWidth=1.5;
    ctx.beginPath(); ctx.arc(pt[0],pt[1],7,0,7); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(pt[0]-13,pt[1]); ctx.lineTo(pt[0]+13,pt[1]);
    ctx.moveTo(pt[0],pt[1]-13); ctx.lineTo(pt[0],pt[1]+13); ctx.stroke();
  }
}

function filmToMri(e, x, y){
  const ds=e.ds, M=e.Minv, t=e.t;
  const fx=x/ds - t[0], fy=y/ds - t[1];
  return [(M[0][0]*fx + M[0][1]*fy)*ds, (M[1][0]*fx + M[1][1]*fy)*ds];
}

function record(e){
  const p = picks[e.id]; if(!p || !p.mri) return;
  // Inverse of the detected display transform. Must match bts/orient.py.
  const nx = META.vol_shape[0], ny = META.vol_shape[1];
  const s = META.orientation_inverse;
  const X = p.mri[0], Y = p.mri[1];
  let i = (s.i_source === 'X') ? X : Y;
  let j = (s.j_source === 'X') ? X : Y;
  if(s.i_flip) i = nx - 1 - i;
  if(s.j_flip) j = ny - 1 - j;
  p.voxel = [Math.round(i), Math.round(j), e.k];
  refresh();
}

function refresh(){
  const rows = E.filter(e=>picks[e.id]&&picks[e.id].voxel).map(e=>({
    id:e.id, label:e.label, ima:e.ima,
    voxel:picks[e.id].voxel,
    film_px:picks[e.id].film? picks[e.id].film.map(v=>Math.round(v)):null,
    mri_px:picks[e.id].mri.map(v=>Math.round(v))
  }));
  document.getElementById('out').value = JSON.stringify(
    {subject:META.subject, reference:META.reference, label_codes:META.label_codes,
     markers:rows}, null, 2);
  E.forEach((e,i)=>{
    const el=document.getElementById('v'+i);
    const p=picks[e.id];
    el.innerHTML = (p&&p.voxel)? 'voxel <span class="val">['+p.voxel.join(', ')+']</span>'
                               : '<span style="color:#6b7280">not set</span>';
  });
}

function reset(){ for(const k in picks) delete picks[k];
  E.forEach((e,i)=>draw(e,i)); refresh(); }
function dl(){ const b=new Blob([document.getElementById('out').value],{type:'application/json'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(b);
  a.download=META.subject+'_biopsy_markers.json'; a.click(); }
function cp(){ const t=document.getElementById('out'); t.select();
  document.execCommand('copy'); }

const rowsEl = document.getElementById('rows');
E.forEach((e,i)=>{
  const div=document.createElement('div'); div.className='row';
  div.innerHTML =
    '<div class="pane"><canvas id="f'+i+'" width="'+e.film_w+'" height="'+e.film_h+'"></canvas>'+
    '<div class="k" style="margin-top:5px">film panel &mdash; IMA '+e.ima+'</div></div>'+
    '<div class="pane"><canvas id="m'+i+'" width="'+e.mri_w+'" height="'+e.mri_h+'"></canvas>'+
    '<div class="k" style="margin-top:5px">MRI slice k='+e.k+'</div></div>'+
    '<div class="info"><span class="tag" style="background:'+e.color+'">'+
      'marker '+e.id+' &middot; '+e.label+'</span>'+
    '<div class="k" style="margin-top:10px">IMA '+e.ima+' &rarr; k = '+e.k+'<br>'+
    'registration MI '+e.mi+', overlap '+e.overlap+'</div>'+
    '<div class="k" style="margin-top:10px" id="v'+i+'">not set</div></div>';
  rowsEl.appendChild(div);

  const fimg=new Image(), mimg=new Image();
  e._fimg=fimg; e._mimg=mimg;
  let n=0; const go=()=>{ if(++n==2) draw(e,i); };
  fimg.onload=go; mimg.onload=go;
  fimg.src='data:image/png;base64,'+e.film_png;
  mimg.src='data:image/png;base64,'+e.mri_png;

  document.getElementById('f'+i).addEventListener('click',ev=>{
    const r=ev.target.getBoundingClientRect();
    const x=(ev.clientX-r.left)*ev.target.width/r.width;
    const y=(ev.clientY-r.top)*ev.target.height/r.height;
    picks[e.id]=picks[e.id]||{};
    picks[e.id].film=[x,y];
    picks[e.id].mri=filmToMri(e,x,y);
    draw(e,i); record(e);
  });
  document.getElementById('m'+i).addEventListener('click',ev=>{
    const r=ev.target.getBoundingClientRect();
    const x=(ev.clientX-r.left)*ev.target.width/r.width;
    const y=(ev.clientY-r.top)*ev.target.height/r.height;
    picks[e.id]=picks[e.id]||{};
    picks[e.id].mri=[x,y];
    draw(e,i); record(e);
  });
});
refresh();
</script></body></html>
""".replace("__DATA__", data).replace("__META__", meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("out_dir")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    build(a.config, a.out_dir, a.root)


if __name__ == "__main__":
    main()
