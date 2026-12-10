"""Local browser interface for direct biopsy-point localisation on T1ce.

The remaining private cases do not provide a complete IMA-labelled panel grid,
so this tool records the operator's click directly on an axial T1ce slice.  It
keeps the photographed film available as a visual reference but never infers a
coordinate from it.

Run from the project root:
  PYTHONPATH=private_preprocessing python -m bts.biopsy_click_server
"""
from __future__ import annotations

import argparse
import io
import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import nibabel as nib
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
LABEL_CODES = {
    "tumor_core": 1,
    "necrosis": 2,
    "infiltrative_edema": 3,
    "reactive_edema": 4,
    "normal": 5,
}
SUBJECTS = {
    "sub-02": {
        "photo": "data/sub-02/Biopsy/IMG_2960.JPG",
        "markers": [
            ("1", "necrosis"),
            ("2", "reactive_edema"),
            ("3", "normal"),
            ("4", "tumor_core"),
            ("5", "infiltrative_edema"),
        ],
    },
    "sub-03": {
        "photo": "data/sub-03/Biopsy/photo_2016-12-04_10-17-10.jpg",
        "markers": [
            ("1", "tumor_core"),
            ("2", "infiltrative_edema"),
            ("3", "reactive_edema"),
            ("4", "normal"),
        ],
    },
}


def reference_path(subject: str) -> Path:
    return ROOT / "derivatives" / "nifti" / subject / f"{subject}_t1ce.nii.gz"


def png_slice(subject: str, k: int) -> bytes:
    vol = nib.load(reference_path(subject)).get_fdata(dtype=np.float32)
    if not 0 <= k < vol.shape[2]:
        raise ValueError("slice index is outside the T1ce volume")
    a = vol[:, :, k]
    lo, hi = np.percentile(a[np.isfinite(a)], (1, 99.5))
    pixels = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    # Array rows correspond to i and columns to j. The same convention is used
    # when converting a canvas click back to a voxel coordinate.
    im = Image.fromarray((pixels * 255).astype(np.uint8)).resize((512, 512))
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def page() -> bytes:
    subjects = {
        subject: {
            "shape": nib.load(reference_path(subject)).shape[:3],
            "markers": [{"id": marker_id, "label": label}
                        for marker_id, label in data["markers"]],
        }
        for subject, data in SUBJECTS.items()
    }
    payload = json.dumps(subjects, ensure_ascii=False)
    labels = json.dumps(list(LABEL_CODES), ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8"><title>ثبت نقطهٔ بایوپسی</title>
<style>
body{{font:15px system-ui,sans-serif;margin:0;background:#111827;color:#e5e7eb}}
main{{max-width:1320px;margin:auto;padding:24px}} h1{{margin:0 0 8px;font-size:24px}}
.note{{color:#cbd5e1;line-height:1.7}} .grid{{display:grid;grid-template-columns:300px 540px 1fr;gap:20px;margin-top:20px;align-items:start}}
.card{{background:#1f2937;border:1px solid #374151;border-radius:10px;padding:14px;margin-bottom:10px}}
.active{{border-color:#60a5fa;background:#172554}} button,select,input{{font:inherit}}
button{{background:#2563eb;border:0;color:white;padding:9px 13px;border-radius:7px;cursor:pointer;margin:4px 0}}
button.secondary{{background:#475569}} select{{width:100%;margin-top:8px;padding:5px}}
canvas{{width:512px;height:512px;max-width:100%;cursor:crosshair;border:1px solid #64748b;background:black}}
input[type=range]{{width:512px;max-width:100%}} img{{width:100%;max-height:500px;object-fit:contain;background:#000}}
.muted{{color:#94a3b8;font-size:13px;line-height:1.6}} .ok{{color:#86efac}} .bad{{color:#fca5a5}}
</style></head><body><main>
<h1>ثبت مستقیم نقاط بایوپسی روی حجم T1ce</h1>
<p class="note">نشانگر را از ستون راست انتخاب کنید، با نوار برش به صفحهٔ متناظر بروید و روی خودِ MRI کلیک کنید. عکس فیلم فقط مرجع دیداری است. دکمهٔ «ذخیره» مختصات را در سرور ثبت می‌کند.</p>
<p><label>کیس <select id="subject"></select></label> <span id="shape" class="muted"></span></p>
<div class="grid"><section><div id="markers"></div><button id="save">ذخیرهٔ همهٔ نقاط</button><div id="status" class="muted"></div></section>
<section><canvas id="view" width="512" height="512"></canvas><div><input id="slice" type="range" min="0" step="1"><span id="sliceLabel"></span></div><p class="muted">مبدأ مختصات در فایل ذخیره‌شده، حجم T1ce است. IMA ثبت‌شده برابر شمارهٔ برش به‌علاوهٔ یک است.</p></section>
<section><div class="card"><b>عکس فیلم برای تطبیق</b><img id="film" alt="Biopsy film"></div></section></div>
</main><script>
const SUBJECTS={payload}, LABELS={labels};
let subject='sub-02', active='1', picks={{}};
const sel=document.querySelector('#subject'), cards=document.querySelector('#markers'), canvas=document.querySelector('#view'), ctx=canvas.getContext('2d'), slider=document.querySelector('#slice');
Object.keys(SUBJECTS).forEach(s=>sel.add(new Option(s,s))); sel.value=subject;
function state(){{ return picks[subject]||(picks[subject]={{}}); }}
function renderCards(){{ cards.innerHTML=''; SUBJECTS[subject].markers.forEach(m=>{{ const p=state()[m.id]; const d=document.createElement('div'); d.className='card '+(active===m.id?'active':''); const options=LABELS.map(x=>`<option ${{(p?.label||m.label)===x?'selected':''}} value="${{x}}">${{x}}</option>`).join(''); d.innerHTML=`<b>نشانگر ${{m.id}}</b><select>${{options}}</select><div class="muted">${{p?.voxel ? 'مختصات: ['+p.voxel.join(', ')+']' : 'ثبت نشده'}}</div>`; d.onclick=()=>{{active=m.id;renderCards();draw();}}; d.querySelector('select').onchange=e=>{{const q=state()[m.id]||{{}}; q.label=e.target.value; state()[m.id]=q; renderCards();}}; cards.append(d); }}); }}
function loadSlice(){{ const k=Number(slider.value); document.querySelector('#sliceLabel').textContent='برش '+k+' از '+(SUBJECTS[subject].shape[2]-1); const im=new Image(); im.onload=()=>{{ctx.drawImage(im,0,0,512,512); drawMarks();}}; im.src='/slice?subject='+subject+'&k='+k+'&t='+Date.now(); }}
function drawMarks(){{ const shape=SUBJECTS[subject].shape, k=Number(slider.value); Object.entries(state()).forEach(([id,p])=>{{ if(!p.voxel||p.voxel[2]!==k)return; const x=p.voxel[1]*511/(shape[1]-1), y=p.voxel[0]*511/(shape[0]-1); ctx.strokeStyle=id===active?'#facc15':'#22c55e'; ctx.lineWidth=3; ctx.beginPath();ctx.arc(x,y,10,0,2*Math.PI);ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.fillText(id,x+13,y-12); }}); }}
function draw(){{loadSlice();}}
function setSubject(s){{subject=s;active=SUBJECTS[s].markers[0].id; const n=SUBJECTS[s].shape[2]; slider.max=n-1;slider.value=Math.floor(n/2);document.querySelector('#shape').textContent='ابعاد: '+SUBJECTS[s].shape.join(' × ');document.querySelector('#film').src='/film?subject='+s;renderCards();draw();}}
canvas.onclick=e=>{{const r=canvas.getBoundingClientRect(), shape=SUBJECTS[subject].shape; const x=(e.clientX-r.left)*512/r.width, y=(e.clientY-r.top)*512/r.height; const existing=state()[active]||{{label:SUBJECTS[subject].markers.find(m=>m.id===active).label}}; existing.voxel=[Math.round(y*(shape[0]-1)/511),Math.round(x*(shape[1]-1)/511),Number(slider.value)];state()[active]=existing;renderCards();draw();}};
slider.oninput=draw; sel.onchange=e=>setSubject(e.target.value);
document.querySelector('#save').onclick=async()=>{{const required=SUBJECTS[subject].markers.map(m=>m.id); const missing=required.filter(id=>!state()[id]?.voxel); if(missing.length){{document.querySelector('#status').innerHTML='<span class="bad">نشانگرهای ثبت‌نشده: '+missing.join(', ')+'</span>';return;}} const r=await fetch('/save',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{subject,markers:state()}})}}); const out=await r.json(); document.querySelector('#status').innerHTML=r.ok?'<span class="ok">'+out.message+'</span>':'<span class="bad">'+out.error+'</span>';}};
setSubject(subject);
</script></body></html>"""
    return html.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data: bytes, content_type: str, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                return self.send_bytes(page(), "text/html; charset=utf-8")
            subject = query.get("subject", [""])[0]
            if subject not in SUBJECTS:
                raise ValueError("unknown subject")
            if parsed.path == "/slice":
                return self.send_bytes(png_slice(subject, int(query["k"][0])), "image/png")
            if parsed.path == "/film":
                film = (ROOT / SUBJECTS[subject]["photo"]).read_bytes()
                return self.send_bytes(film, "image/jpeg")
            self.send_error(HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError) as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, str(exc))

    def do_POST(self):
        if self.path != "/save":
            return self.send_error(HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers["Content-Length"])
            payload = json.loads(self.rfile.read(length))
            subject = payload["subject"]
            if subject not in SUBJECTS:
                raise ValueError("unknown subject")
            shape = nib.load(reference_path(subject)).shape[:3]
            expected = dict(SUBJECTS[subject]["markers"])
            rows = []
            for marker_id, default_label in expected.items():
                clicked = payload["markers"][marker_id]
                voxel = clicked["voxel"]
                if len(voxel) != 3 or any(not isinstance(v, int) for v in voxel):
                    raise ValueError(f"invalid voxel for marker {marker_id}")
                if any(v < 0 or v >= n for v, n in zip(voxel, shape)):
                    raise ValueError(f"out-of-range voxel for marker {marker_id}")
                label = clicked.get("label", default_label)
                if label not in LABEL_CODES:
                    raise ValueError(f"invalid label for marker {marker_id}")
                rows.append({"id": marker_id, "label": label, "ima": voxel[2] + 1,
                             "voxel": voxel, "source": "direct_t1ce_click"})
            out_dir = ROOT / "derivatives" / "click"
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{subject}_biopsy_markers.json"
            data = {"subject": subject, "reference": str(reference_path(subject).relative_to(ROOT)),
                    "label_codes": LABEL_CODES, "markers": rows,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "method": "direct operator click on axial T1ce"}
            out.write_text(json.dumps(data, indent=2), encoding="utf-8")
            self.send_bytes(json.dumps({"message": f"ذخیره شد: {out.relative_to(ROOT)}"}, ensure_ascii=False).encode(), "application/json")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.send_bytes(json.dumps({"error": str(exc)}, ensure_ascii=False).encode(), "application/json", HTTPStatus.BAD_REQUEST)

    def log_message(self, *_args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
