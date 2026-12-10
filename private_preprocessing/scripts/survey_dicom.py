"""Survey a raw Siemens DICOM study: one row per series."""
import os, sys, glob
import pydicom

root = sys.argv[1]
rows = []
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d)
    if not os.path.isdir(p):
        continue
    files = sorted(glob.glob(os.path.join(p, "*.IMA")) + glob.glob(os.path.join(p, "*.dcm")))
    if not files:
        rows.append((d, len(os.listdir(p)), "NO-DICOM", "", "", "", "", "", ""))
        continue
    try:
        ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
    except Exception as e:
        rows.append((d, len(files), f"ERR {e}", "", "", "", "", "", ""))
        continue
    g = lambda k, default="": str(getattr(ds, k, default))
    rows.append((
        d, len(files),
        g("SeriesDescription"),
        g("Modality") + "/" + g("ImageType")[:60],
        g("Rows") + "x" + g("Columns"),
        g("PixelSpacing") + " th=" + g("SliceThickness"),
        "TR=" + g("RepetitionTime") + " TE=" + g("EchoTime") + " TI=" + g("InversionTime"),
        "CA=" + g("ContrastBolusAgent") + "|" + g("ContrastBolusStartTime"),
        g("AcquisitionTime"),
    ))

hdr = ["dir", "n", "SeriesDescription", "Modality/ImageType", "matrix", "spacing", "TR/TE/TI", "contrast", "acqtime"]
print("\t".join(hdr))
for r in rows:
    print("\t".join(str(x).replace("\n", " ") for x in r))
