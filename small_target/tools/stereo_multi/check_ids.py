# -*- coding: utf-8 -*-
"""Independent check of the views that went into calibration (report/ErrorDotsReport.json of a calib_v3 run).

1) exclusivity: in each image, no blob (image point) may be used by two views (targets) -> count points of a view that
   coincide (< 0.5 px) with a point of another view of the same image
2) ID integrity: for the same target in consecutive frames, every ID moves by the stage step; count IDs whose
   displacement deviates > 5 px from the frame-pair median and classify them with the target's own lattice
   (affine image<-grid fitted per view): a deviation of >= 0.5 grid units = real ID shift, else centroid noise
3) whole-grid shift: the frame-pair median step must equal the global median step (+-5 px), otherwise every ID of
   the target is shifted by the same lattice vector
4) target label of each view from the grid +u direction (works for OFF runs too, where names carry no target id)
usage: python check_ids.py <ErrorDotsReport.json> [pitch_um=1000]
"""
import sys, json, re
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree

rep = json.load(open(sys.argv[1], encoding='utf-8'))
pitch_um = float(sys.argv[2]) if len(sys.argv) > 2 else 1000.0
names = rep['debug']['names_detected']
OBJ = rep['debug']['object_points']
IMG = rep['debug']['image_points']
tvecs = np.array(rep['debug']['tvecs']).reshape(len(names), 3)
pv = np.array(rep['error']['per_view_reprojection'])

views = []
for i, (n, o, p) in enumerate(zip(names, OBJ, IMG)):
    m = re.match(r'(.*?/)?frame_(\d+)\.\w+(#(\S+))?$', n)
    frame = int(m.group(2))
    uv = np.rint(np.array(o)[:, :2] / pitch_um).astype(int)
    xy = np.array(p, dtype=np.float64).reshape(-1, 2)
    # affine image <- grid: xy = [u v 1] @ M (3x2)
    M, *_ = np.linalg.lstsq(np.hstack([uv, np.ones((len(uv), 1))]), xy, rcond=None)
    u_deg = float(np.degrees(np.arctan2(M[0, 1], M[0, 0]))) % 360.0
    label = 'T%03d' % (45 * (int(round(u_deg / 45.0)) % 8))
    views.append(dict(i=i, frame=frame, tid=m.group(4), label=label, u_deg=u_deg, uv=uv, xy=xy, M=M,
                      ids={tuple(k): j for j, k in enumerate(uv)}))

print(f'views={len(views)}  frames={len(set(v["frame"] for v in views))}  points={sum(len(v["uv"]) for v in views)}')
by_label = defaultdict(list)
for v in views:
    by_label[v['label']].append(v)
print('views per +u label:', {k: len(x) for k, x in sorted(by_label.items())})
if any(v['tid'] for v in views):
    mism = [(v['frame'], v['tid'], v['label']) for v in views if v['tid'] and v['tid'].split('_')[0] != v['label']]
    print('views whose target_id != +u label from the points:', len(mism), mism[:5])
    print('u_deg spread per target_id:', {t: (round(min(x), 2), round(max(x), 2)) for t, x in
                                          sorted({t: [v['u_deg'] for v in views if v['tid'] == t] for t in set(v['tid'] for v in views)}.items())})

# 1) exclusivity
by_frame = defaultdict(list)
for v in views:
    by_frame[v['frame']].append(v)
multi_frames = sorted(f for f, vs in by_frame.items() if len(vs) > 1)
shared = 0
for f in multi_frames:
    vs = by_frame[f]
    for a in range(len(vs)):
        tree = cKDTree(np.vstack([vs[b]['xy'] for b in range(len(vs)) if b != a]))
        d, _ = tree.query(vs[a]['xy'], k=1)
        shared += int((d < 0.5).sum())
print(f'frames with >1 view: {len(multi_frames)}; points shared between views of one image: {shared}')

# 2) + 3) ID integrity between consecutive frames of the same target
key = 'tid' if any(v['tid'] for v in views) else 'label'
seq = defaultdict(dict)
for v in views:
    seq[v[key]][v['frame']] = v
pairs = []
for t, fr in seq.items():
    for f in sorted(fr):
        if f + 1 in fr:
            a, b = fr[f], fr[f + 1]
            common = sorted(set(a['ids']) & set(b['ids']))
            if not common:
                continue
            ia = [a['ids'][k] for k in common]
            ib = [b['ids'][k] for k in common]
            d = b['xy'][ib] - a['xy'][ia]
            med = np.median(d, axis=0)
            dev = d - med
            pairs.append(dict(t=t, f=f, n=len(common), med=med, dev=dev, xa=a['xy'][ia], M=a['M'], keys=common))
checks = sum(p['n'] for p in pairs)
steps = np.array([p['med'] for p in pairs])
gstep = np.median(steps, axis=0)
print(f'consecutive same-target pairs: {len(pairs)}  ID checks: {checks}  global median step px: ({gstep[0]:.2f}, {gstep[1]:.2f})')
bad = []
for p in pairs:
    nrm = np.linalg.norm(p['dev'], axis=1)
    Ainv = np.linalg.inv(p['M'][:2].T)  # grid units of a pixel vector
    for j in np.flatnonzero(nrm > 5):
        g = Ainv @ p['dev'][j]
        bad.append(dict(t=p['t'], f=p['f'], key=p['keys'][j], dev_px=float(nrm[j]), dev_grid=g,
                        id_shift=bool(np.abs(g).max() >= 0.5), x=float(p['xa'][j][0]), y=float(p['xa'][j][1])))
print(f'IDs with |displacement - median| > 5 px: {len(bad)}  (real ID shifts >= 0.5 grid unit: {sum(b["id_shift"] for b in bad)}, '
      f'centroid noise: {sum(not b["id_shift"] for b in bad)})')
for b in bad[:20]:
    print(f'   {b["t"]} frame {b["f"]}->{b["f"]+1} id {b["key"]} dev={b["dev_px"]:.2f}px ({b["dev_grid"][0]:+.2f},{b["dev_grid"][1]:+.2f} grid) at x={b["x"]:.0f} y={b["y"]:.0f}')
allnrm = np.concatenate([np.linalg.norm(p['dev'], axis=1) for p in pairs]) if pairs else np.zeros(0)
if len(allnrm):
    print(f'deviation px: p50={np.percentile(allnrm, 50):.3f} p99={np.percentile(allnrm, 99):.3f} p99.99={np.percentile(allnrm, 99.99):.3f} max={allnrm.max():.3f}')
off = [(p['t'], p['f'], np.round(p['med'], 2).tolist()) for p in pairs if np.linalg.norm(p['med'] - gstep) > 5]
print(f'pairs whose median step deviates > 5 px from the global step (whole-grid shift / target mix): {len(off)} {off[:10]}')

# 4) groups as the tool forms them (folder + target id) and tvec jumps inside them
print('per-target groups (frames, first-last, points, mean per-view RMS):')
for t, fr in sorted(seq.items()):
    fs = sorted(fr)
    print(f'   {t}: {len(fs)} views, frames {fs[0]}-{fs[-1]}, points {sum(len(fr[f]["uv"]) for f in fs)}, '
          f'per-view RMS mean {np.mean([pv[fr[f]["i"]] for f in fs]):.4f} max {np.max([pv[fr[f]["i"]] for f in fs]):.4f}')
# tvec step inside the groups the tool used: for ON, group = folder + target id; for OFF, group = folder (all views)
groups = defaultdict(list)
for v in views:
    groups[v['tid'] if v['tid'] else 'all'].append(v)
for g, vs in sorted(groups.items()):
    vs = sorted(vs, key=lambda v: (v['frame'], v['i']))
    st = np.array([np.linalg.norm(tvecs[b['i']] - tvecs[a['i']]) for a, b in zip(vs[:-1], vs[1:])]) / 1000.0
    if len(st):
        print(f'   group {g}: consecutive |dtvec| mm median {np.median(st):.3f}, max {st.max():.3f}, steps > 2x median: {int((st > 2 * np.median(st)).sum())}')
