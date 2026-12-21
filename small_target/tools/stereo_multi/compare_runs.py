# -*- coding: utf-8 -*-
"""Compare two calib_v3 output folders.
usage: python compare_runs.py <out_a> <out_b> [--strip-target]
 - LotaCalibrationResult.json: byte compare + K / dist / RMS / transport
 - report/ErrorDotsReport.json: byte compare, per-view names / point counts / max |diff| of points, rvecs, tvecs
   (--strip-target: drop the '#Txxx' suffix of the names before comparing, for OFF vs ON on single-target data)
 - LUT maps (map_x/map_y .tiff/.bin, forward and backward): byte compare
 - report/Blob_Grid_Assignment_Summary.html: frame stats table rows (image, success, counts, ...)
 - debug file listing (relative paths) under report/
"""
import sys, json, re, hashlib, filecmp
from pathlib import Path
import numpy as np

A, B = Path(sys.argv[1]), Path(sys.argv[2])
strip = '--strip-target' in sys.argv


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def j(p):
    return json.loads(p.read_text(encoding='utf-8'))


print('==', A, 'vs', B)
# 1) calibration result
ca, cb = A / 'LotaCalibrationResult.json', B / 'LotaCalibrationResult.json'
print('LotaCalibrationResult.json identical bytes:', filecmp.cmp(ca, cb, shallow=False))
ja, jb = j(ca), j(cb)
for k in ('camera_matrix', 'distortion', 'error', 'transport', 'resolution', 'cam_center_x', 'cam_center_y', 'map_width', 'map_height'):
    print(f'  {k}: A={ja[k]}  B={jb[k]}  equal={ja[k] == jb[k]}')

# 2) error dots (per-view)
ea, eb = A / 'report' / 'ErrorDotsReport.json', B / 'report' / 'ErrorDotsReport.json'
print('ErrorDotsReport.json identical bytes:', filecmp.cmp(ea, eb, shallow=False))
da, db = j(ea), j(eb)
na, nb = da['debug']['names_detected'], db['debug']['names_detected']
if strip:
    nb = [re.sub(r'#T\d{3}(_\d+)?$', '', n) for n in nb]
    na = [re.sub(r'#T\d{3}(_\d+)?$', '', n) for n in na]
print(f'  views A={len(na)} B={len(nb)} names equal={na == nb}')
ca_ = [len(x) for x in da['debug']['image_points']]
cb_ = [len(x) for x in db['debug']['image_points']]
print(f'  per-view point counts equal={ca_ == cb_} total A={sum(ca_)} B={sum(cb_)}')
if ca_ == cb_:
    dmax = max(float(np.abs(np.array(x) - np.array(y)).max()) for x, y in zip(da['debug']['image_points'], db['debug']['image_points']))
    omax = max(float(np.abs(np.array(x) - np.array(y)).max()) for x, y in zip(da['debug']['object_points'], db['debug']['object_points']))
    print(f'  max |image_points diff|={dmax}  max |object_points diff|={omax}')
for k in ('rvecs', 'tvecs'):
    x, y = np.array(da['debug'][k]), np.array(db['debug'][k])
    print(f'  {k} max |diff| = {float(np.abs(x - y).max()) if x.shape == y.shape else "shape " + str(x.shape) + " vs " + str(y.shape)}')
pa, pb = da['error']['per_view_reprojection'], db['error']['per_view_reprojection']
print(f'  per_view_reprojection equal={pa == pb}')

# 3) LUT maps
for sub in ('', 'calibration_lut_backward'):
    for n in ('map_x.tiff', 'map_y.tiff', 'map_x.bin', 'map_y.bin'):
        fa, fb = A / sub / n, B / sub / n
        if fa.exists() or fb.exists():
            print(f'  {sub or "."}/{n}: identical={fa.exists() and fb.exists() and filecmp.cmp(fa, fb, shallow=False)}')

# 4) HTML frame stats
def frame_rows(p):
    t = p.read_text(encoding='utf-8')
    t = t[t.index('<h3>Frame stats</h3>'):]
    rows = re.findall(r'<tr>(.*?)</tr>', t)
    return [re.findall(r'<td>(.*?)</td>', r) for r in rows if '<td>' in r]
ra, rb = frame_rows(A / 'report' / 'Blob_Grid_Assignment_Summary.html'), frame_rows(B / 'report' / 'Blob_Grid_Assignment_Summary.html')
if strip:
    ra = [[re.sub(r'#T\d{3}(_\d+)?$', '', r[0])] + r[1:] for r in ra]
    rb = [[re.sub(r'#T\d{3}(_\d+)?$', '', r[0])] + r[1:] for r in rb]
print(f'HTML frame stats rows A={len(ra)} B={len(rb)} equal={ra == rb}')
if ra != rb:
    for x, y in zip(ra, rb):
        if x != y:
            print('   first diff:', x, '|', y)
            break

def app_rows(p):
    t = p.read_text(encoding='utf-8')
    t = t[t.index('<h3>AppConfig</h3>'):t.index('<h3>Frame stats</h3>')]
    return re.findall(r'<tr><th>(.*?)</th><td>(.*?)</td></tr>', t)
aa, ab = dict(app_rows(A / 'report' / 'Blob_Grid_Assignment_Summary.html')), dict(app_rows(B / 'report' / 'Blob_Grid_Assignment_Summary.html'))
print('HTML AppConfig rows differing:', {k: (aa.get(k), ab.get(k)) for k in sorted(set(aa) | set(ab)) if aa.get(k) != ab.get(k)})

# 5) debug file listing
la = sorted(str(p.relative_to(A)) for p in A.rglob('*') if p.is_file())
lb = sorted(str(p.relative_to(B)) for p in B.rglob('*') if p.is_file())
if strip:
    lb = sorted(re.sub(r'_T\d{3}(_\d+)?(?=_)', '', s) for s in lb)
    la = sorted(re.sub(r'_T\d{3}(_\d+)?(?=_)', '', s) for s in la)
print(f'files A={len(la)} B={len(lb)} same names={la == lb}; only in A={sorted(set(la) - set(lb))[:5]} only in B={sorted(set(lb) - set(la))[:5]}')
