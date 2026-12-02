"""Automatic footprint search for hand-held ISS photos against a cloud-free Sentinel-2 mosaic.

Pipeline per frame:
  1. search area = caption region (keywords -> bbox) ∩ circle of R_VIEW_KM around the ISS sub-point
     at photo time; if an already located frame of the same pass exists (<=600 s same camera,
     <=120 s any), the area shrinks around it;
  2. reference = Web Mercator tiles (EOX Sentinel-2 cloudless), zoom chosen from the nadir footprint;
  3. DISK features + LightGlue matching, 8 rotations, slant-range scale buckets,
     coarse screen over all windows -> full matching of the top-K -> MAGSAC homography;
  4. acceptance: >=20 inliers, best >= 1.5x the best rival >10 km away, RMS <= 4 px,
     convex footprint, plausible area, centre inside the region and within view of the orbit.

Output: JSON lines (one per frame, resumable) + optional GeoJSON of accepted footprints.
Run:  python -m issgeoref.locate --frames frames.csv --images-root photos --tle iss.tle
          --regions examples/regions_kyrgyzstan.json --out run.jsonl [--anchors known.geojson]
          [--mode validate] [--geojson located.geojson]
"""
import argparse
import csv
import datetime as dt
import json
import math
import time
from pathlib import Path

import cv2
import kornia
import numpy as np
import torch

from .tiles import EOX, TileSource, gsd, ll2px, px2ll
from .track import Track, dist_km

WIN, STRIDE = 1024, 512          # reference window and grid step, px
ROTS = list(range(0, 360, 45))
KBUCKETS = [1.0, 1.3, 1.7, 2.2]  # slant range / altitude: oblique views cover more ground
R_VIEW_KM = 560                  # footprint centres lie 70-490 km from the sub-point (calibrated on 94 frames)
SENSOR_MM = {'NIKON D1X': 23.7, 'NIKON D2X': 23.7, 'NIKON D2Xs': 23.7, 'NIKON D3': 36.0, 'NIKON D3S': 36.0,
             'NIKON D3X': 36.0, 'NIKON D4': 36.0, 'NIKON D5': 36.0}
DLR = 'https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth'
LGW = 'https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth'


# ---------------------------------------------------------------- models
class Matcher:
    def __init__(self, weights_dir=None):
        from lightglue import LightGlue
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_grad_enabled(False)
        self.disk = kornia.feature.DISK(desc_dim=128).eval().to(self.dev)
        w = Path(weights_dir) / 'disk_depth-save.pth' if weights_dir else None
        sd = torch.load(w, map_location='cpu', weights_only=True) if w else torch.hub.load_state_dict_from_url(DLR, map_location='cpu')
        self.disk.load_state_dict(sd['extractor'], strict=True)
        self.lg = LightGlue(features=None, input_dim=128, add_scale_ori=False, flash=False).eval().to(self.dev)
        w = Path(weights_dir) / 'disk_lightglue.pth' if weights_dir else None
        st = torch.load(w, map_location='cpu', weights_only=True) if w else torch.hub.load_state_dict_from_url(LGW, map_location='cpu')
        for i in range(self.lg.conf.n_layers):
            st = {k.replace(f'self_attn.{i}', f'transformers.{i}.self_attn').replace(f'cross_attn.{i}', f'transformers.{i}.cross_attn'): v
                  for k, v in st.items()}
            st.pop(f'log_assignment.{i}.r', None)
        st.setdefault('confidence_thresholds', self.lg.confidence_thresholds.clone())
        self.lg.load_state_dict(st, strict=True)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def features(self, gray, n, mask=None):
        t = (torch.from_numpy(np.ascontiguousarray(self.clahe.apply(gray))).float()[None, None] / 255.0).to(self.dev)
        f = self.disk(t.expand(-1, 3, -1, -1), n=n, pad_if_not_divisible=True)[0]
        kp, de, sc = f.keypoints, f.descriptors, f.detection_scores
        if mask is not None and len(kp):
            k = kp.round().long().cpu().numpy()
            k[:, 0] = k[:, 0].clip(0, gray.shape[1] - 1)
            k[:, 1] = k[:, 1].clip(0, gray.shape[0] - 1)
            keep = torch.from_numpy(mask[k[:, 1], k[:, 0]] > 0).to(self.dev)
            kp, de, sc = kp[keep], de[keep], sc[keep]
        de = torch.nn.functional.normalize(de, dim=1)
        top = torch.argsort(sc, descending=True)[:1024]
        size = (gray.shape[1], gray.shape[0])
        return dict(kp=kp, de=de, size=size, small=dict(kp=kp[top], de=de[top], size=size, idx=top))

    def match(self, f0, f1):
        def d(f):
            return dict(keypoints=f['kp'][None], descriptors=f['de'][None],
                        image_size=torch.tensor([f['size']], dtype=torch.float32, device=self.dev))
        return self.lg({'image0': d(f0), 'image1': d(f1)})['matches'][0].cpu().numpy()


# ---------------------------------------------------------------- helpers
def parse_time(s):
    s = s.strip()
    for fmt in ('%Y:%m:%d %H:%M:%S', '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M:%SZ'):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def km_bbox(lon, lat, r_km):
    dl = r_km / 111.0
    return (lon - dl / math.cos(math.radians(lat)), lat - dl, lon + dl / math.cos(math.radians(lat)), lat + dl)


def inter(a, b):
    r = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return r if r[0] < r[2] and r[1] < r[3] else None


def centroid(geom):
    c = np.array(geom['coordinates'][0][:-1])
    return float(c[:, 0].mean()), float(c[:, 1].mean())


class Regions:
    """regions JSON: {"regions": {name: [lon0, lat0, lon1, lat1]}, "keywords": [[substring, name], ...],
    "wide": [lon0, lat0, lon1, lat1]}  (keywords matched case-insensitively in the caption)."""

    def __init__(self, path):
        cfg = json.loads(Path(path).read_text(encoding='utf-8'))
        self.regions = {k: tuple(v) for k, v in cfg['regions'].items()}
        self.keys = [(k.lower(), n) for k, n in cfg['keywords']]
        self.wide = tuple(cfg['wide'])

    def bbox(self, caption):
        c = (caption or '').lower().replace('ё', 'е')
        hits = sorted({n for k, n in self.keys if k in c})
        if not hits:
            return None, None
        bb = [self.regions[h] for h in hits]
        return '+'.join(hits), (min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb))


# ---------------------------------------------------------------- search
class Locator:
    def __init__(self, matcher, tiles, topk=6):
        self.m, self.tiles, self.topk = matcher, tiles, topk
        self.cache = {}
        self.deadline = float('inf')

    def ref(self, z, gx, gy):
        key = (z, gx, gy)
        if key not in self.cache:
            if len(self.cache) > 3000:
                self.cache.clear()
            g = self.tiles.mosaic(z, gx, gy, WIN, WIN)
            self.cache[key] = None if (g > 8).mean() < 0.2 else self.m.features(g, 2048)
        return self.cache[key]

    def rotfeats(self, q, s):
        qh, qw = q.shape
        out = []
        for ang in ROTS:
            M = cv2.getRotationMatrix2D((qw / 2, qh / 2), ang, 1.0)
            c, sn = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(qh * sn + qw * c), int(qh * c + qw * sn)
            M[0, 2] += nw / 2 - qw / 2
            M[1, 2] += nh / 2 - qh / 2
            rot = cv2.warpAffine(q, M, (nw, nh))
            mask = cv2.erode(cv2.warpAffine(np.full_like(q, 255), M, (nw, nh)), np.ones((9, 9), np.uint8))
            f = self.m.features(rot, 2048, mask)
            Mi = cv2.invertAffineTransform(M)
            orig = (f['kp'].cpu().numpy() @ Mi[:, :2].T + Mi[:, 2]) / s  # pixels of the full-size photo
            out.append((ang, f, orig))
        return out

    def locate(self, image_path, width_nadir_m, bbox, sp):
        W = width_nadir_m * 1.3
        lat_c = (bbox[1] + bbox[3]) / 2
        z = next((zz for zz in range(14, 6, -1) if W / gsd(zz, lat_c) <= 760), 7)
        g_z = gsd(z, lat_c)
        full = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_GRAYSCALE)
        H0, W0 = full.shape
        qf = {}

        def qfeat(kb):
            if kb not in qf:
                lq = int(min(1000, max(250, width_nadir_m * kb / g_z)))
                s = lq / max(H0, W0)
                q = cv2.resize(full, (round(W0 * s), round(H0 * s)), interpolation=cv2.INTER_AREA)
                qf[kb] = self.rotfeats(q, s)
            return qf[kb]

        x0, y1 = ll2px(bbox[0], bbox[1], z)
        x1, y0 = ll2px(bbox[2], bbox[3], z)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cells = sorted(((gx, gy) for gx in range(int(x0 // STRIDE * STRIDE) - STRIDE, int(x1) + 1, STRIDE)
                        for gy in range(int(y0 // STRIDE * STRIDE) - STRIDE, int(y1) + 1, STRIDE)),
                       key=lambda c: (c[0] + WIN / 2 - cx) ** 2 + (c[1] + WIN / 2 - cy) ** 2)
        screen, partial = [], False
        for gx, gy in cells:  # coarse screen: 1024 strongest keypoints, all windows, all rotations
            if time.time() > self.deadline:
                partial = True
                break
            rf = self.ref(z, gx, gy)
            if rf is None:
                continue
            rkp = rf['kp'].cpu().numpy()
            kb = kbucket(dist_km(px2ll(gx + WIN / 2, gy + WIN / 2, z), sp), sp[2]) if sp else 1.3
            sidx = rf['small']['idx'].cpu().numpy()
            for ang, f, orig in qfeat(kb):
                mm = self.m.match(f['small'], rf['small'])
                if len(mm) < 8:
                    continue
                Hm, inl = cv2.findHomography(orig[f['small']['idx'].cpu().numpy()[mm[:, 0]]], rkp[sidx[mm[:, 1]]],
                                             cv2.USAC_MAGSAC, 4.0)
                screen.append((int(inl.sum()) if inl is not None else 0, gx, gy, ang, kb))
        screen.sort(reverse=True)
        cands = []
        for n0, gx, gy, ang, kb in screen[:self.topk]:  # full matching of the best windows
            rf = self.ref(z, gx, gy)
            _, f, orig = next(t for t in qfeat(kb) if t[0] == ang)
            mm = self.m.match(f, rf)
            if len(mm) < 12:
                continue
            src = orig[mm[:, 0]]
            dst = rf['kp'].cpu().numpy()[mm[:, 1]] + np.array([gx, gy])
            Hm, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0)
            if Hm is None:
                continue
            keep = inl.ravel() > 0
            n = int(keep.sum())
            cm = cv2.perspectiveTransform(np.array([[[0, 0], [W0, 0], [W0, H0], [0, H0]]], np.float64), Hm)[0]
            cen = cv2.perspectiveTransform(np.array([[[W0 / 2, H0 / 2]]], np.float64), Hm)[0][0]
            cll = px2ll(*cen, z)
            hull = cv2.convexHull(src[keep].astype(np.float32)) if n >= 3 else None
            poly = cm.astype(np.float32)
            resid = cv2.perspectiveTransform(src[keep][None], Hm)[0] - dst[keep]
            cands.append(dict(inliers=n, screen=n0, ang=ang, kb=kb, z=z, corners=[px2ll(x, y, z) for x, y in cm], center=cll,
                              hull_frac=float(cv2.contourArea(hull) / (W0 * H0)) if hull is not None else 0.0,
                              convex=bool(cv2.isContourConvex(poly.reshape(-1, 1, 2))),
                              area_ratio=abs(cv2.contourArea(poly)) * gsd(z, cll[1]) ** 2
                              / ((width_nadir_m * kb) ** 2 * min(H0, W0) / max(H0, W0)),
                              rms_ref_px=float(np.sqrt((resid ** 2).sum(1).mean())), gsd_m=gsd(z, cll[1])))
        cands.sort(key=lambda c: -c['inliers'])
        res = dict(z=z, width_nadir_m=width_nadir_m, subpoint=sp, n_windows=len(cells), n_screen=len(screen), partial=partial)
        if not cands:
            return dict(res, status='timeout' if partial else 'no_candidate')
        best = cands[0]
        rivals = [c['inliers'] for c in cands[1:] if dist_km(c['center'], best['center']) > max(10, width_nadir_m / 1000)]
        second = max(rivals) if rivals else 0
        ebb = (bbox[0] - .4, bbox[1] - .3, bbox[2] + .4, bbox[3] + .3)
        checks = dict(inliers_ge_20=best['inliers'] >= 20, unique=best['inliers'] >= 1.5 * second,
                      hull_ge_01=best['hull_frac'] >= 0.1, convex=best['convex'],
                      area_ok=0.2 <= best['area_ratio'] <= 15, rms_le_4=best['rms_ref_px'] <= 4.0,
                      in_region=ebb[0] <= best['center'][0] <= ebb[2] and ebb[1] <= best['center'][1] <= ebb[3],
                      near_track=(not sp) or dist_km(best['center'], sp) <= R_VIEW_KM + 100)
        ok = all(bool(v) for v in checks.values())
        return dict(res, status='located' if ok else ('timeout' if partial else 'rejected'), best=best,
                    second_inliers=second, checks={k: bool(v) for k, v in checks.items()})


def kbucket(d_km, h_km):
    k = math.sqrt(h_km ** 2 + d_km ** 2) / h_km
    return min(KBUCKETS, key=lambda b: abs(math.log(b / k)))


def nadir_width_m(row, alt_km):
    try:
        f35 = float(row.get('focal35') or 0)
    except ValueError:
        f35 = 0
    if f35 > 0:
        return alt_km * 1000 * 36.0 / f35
    sensor = float(row.get('sensor_mm') or SENSOR_MM.get((row.get('camera') or '').strip(), 23.7))
    return alt_km * 1000 * sensor / float(row.get('focal_mm') or 400)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True, help='CSV: id,image,datetime_utc,camera,focal_mm[,focal35,sensor_mm],caption')
    ap.add_argument('--images-root', default='.', help='folder that image paths in --frames are relative to')
    ap.add_argument('--tle', required=True, help='ISS TLE history (2-line text)')
    ap.add_argument('--regions', required=True, help='regions/keywords JSON (see examples/)')
    ap.add_argument('--out', required=True, help='JSON lines output; appended, rerun resumes')
    ap.add_argument('--anchors', help='GeoJSON of known footprints (property "id"): seeds and validation truth')
    ap.add_argument('--mode', choices=['run', 'validate'], default='run',
                    help='validate = locate the anchor frames themselves without seeds and report the error')
    ap.add_argument('--layer', default='2020', help='EOX s2cloudless year (2018-2024)')
    ap.add_argument('--tiles-cache', default='tiles-cache')
    ap.add_argument('--weights-dir', help='local disk_depth-save.pth and disk_lightglue.pth (default: download)')
    ap.add_argument('--scale-mult', type=float, default=1.0)
    ap.add_argument('--topk', type=int, default=6)
    ap.add_argument('--max-sec', type=float, default=240, help='time limit per frame, s (0 = none)')
    ap.add_argument('--bbox-file', help='JSON {id: [lon0,lat0,lon1,lat1]} overriding the search area')
    ap.add_argument('--previous', nargs='*', default=[], help='earlier JSON lines outputs: their located frames are seeds and are skipped')
    ap.add_argument('--ids', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--geojson', help='write accepted footprints of all runs in --out to this GeoJSON')
    a = ap.parse_args()

    frames = list(csv.DictReader(open(a.frames, encoding='utf-8-sig')))
    byid = {r['id']: r for r in frames}
    times = {r['id']: parse_time(r['datetime_utc']) for r in frames}
    track, regions = Track(a.tle), Regions(a.regions)
    truth = {}
    if a.anchors:
        for f in json.loads(Path(a.anchors).read_text(encoding='utf-8'))['features']:
            if f.get('geometry'):
                truth[str(f['properties']['id'])] = f['geometry']
    override = json.loads(Path(a.bbox_file).read_text(encoding='utf-8')) if a.bbox_file else {}
    out = Path(a.out)
    done = {}
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            if line.strip():
                d = json.loads(line)
                done[d['id']] = d
    seeds = {} if a.mode == 'validate' else {k: centroid(g) for k, g in truth.items()}
    for prev in a.previous:
        for line in Path(prev).read_text(encoding='utf-8').splitlines():
            d = json.loads(line) if line.strip() else None
            if d and d['status'] == 'located' and a.mode == 'run':
                seeds[d['id']] = tuple(d['best']['center'])
    seeds.update({k: tuple(d['best']['center']) for k, d in done.items() if d['status'] == 'located'})
    if a.mode == 'validate':
        targets = [r for r in frames if r['id'] in truth]
    else:
        targets = [r for r in frames if r['id'] not in truth and r['id'] not in seeds]
    if a.ids:
        ids = set(a.ids.split(','))
        targets = [r for r in targets if r['id'] in ids]
    targets = [r for r in targets if r['id'] not in done]
    if a.limit:
        targets = targets[:a.limit]

    def prior(r):
        t = times[r['id']]
        sp = track.subpoint(t) if t else None
        if r['id'] in override:
            return 'manual', tuple(override[r['id']]), sp
        name, bb = regions.bbox(r.get('caption', ''))
        if sp:
            cb = km_bbox(sp[0], sp[1], R_VIEW_KM)
            if bb:
                bb = inter(bb, cb) or bb
            else:
                bb, name = inter(cb, regions.wide), 'track'
        best = None
        if t and a.mode == 'run':
            for sid, c in seeds.items():
                if sid == r['id'] or not times.get(sid):
                    continue
                d = abs((times[sid] - t).total_seconds())
                if (byid[sid].get('camera') == r.get('camera') and d <= 600) or d <= 120:
                    if best is None or d < best[0]:
                        best = (d, c, sid)
        if best:
            bb2 = inter(bb, km_bbox(best[1][0], best[1][1], min(500, 120 + 7.5 * best[0]))) if bb else \
                km_bbox(best[1][0], best[1][1], min(500, 120 + 7.5 * best[0]))
            if bb2:
                return f'{name or "pass"}|seed:{best[2]}:{int(best[0])}s', bb2, sp
        return name, bb, sp

    if a.mode == 'run':  # frames next to a seed and with small areas first
        def order(r):
            n, bb, _ = prior(r)
            return (0 if n and '|seed' in n else 1, (bb[2] - bb[0]) * (bb[3] - bb[1]) if bb else 99)
        targets.sort(key=order)
    print(f'targets {len(targets)}, done {len(done)}, seeds {len(seeds)}', flush=True)
    loc = Locator(Matcher(a.weights_dir), TileSource(EOX.format(year=a.layer), Path(a.tiles_cache) / a.layer), a.topk)
    t_all = time.time()
    with open(out, 'a', encoding='utf-8') as fo:
        for k, r in enumerate(targets):
            t0 = time.time()
            loc.deadline = t0 + a.max_sec if a.max_sec > 0 else float('inf')
            name, bb, sp = prior(r)
            row = dict(id=r['id'], image=r['image'], caption=r.get('caption', ''), datetime_utc=r['datetime_utc'],
                       region=name, bbox=bb, scale_mult=a.scale_mult, layer=a.layer)
            if bb is None:
                row['status'] = 'no_region'
            else:
                try:
                    width = nadir_width_m(r, sp[2] if sp else 400.0) * a.scale_mult
                    row.update(loc.locate(Path(a.images_root) / r['image'], width, bb, sp))
                except Exception as e:  # keep going; the error is recorded in the row
                    row.update(status='error', error=repr(e))
            if a.mode == 'validate' and row.get('best'):
                row['err_km'] = dist_km(row['best']['center'], centroid(truth[r['id']]))
            if a.mode == 'run' and row['status'] == 'located':
                seeds[r['id']] = tuple(row['best']['center'])
            row['seconds'] = round(time.time() - t0, 1)
            fo.write(json.dumps(row, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
            fo.flush()
            b = row.get('best') or {}
            print(f"[{k + 1}/{len(targets)}] {r['id']} {row['status']} region={name} inliers={b.get('inliers')} "
                  f"rival={row.get('second_inliers')} err_km={row.get('err_km', '')} {row['seconds']}s "
                  f"total={int(time.time() - t_all)}s", flush=True)
    if a.geojson:
        feats = []
        for line in out.read_text(encoding='utf-8').splitlines():
            d = json.loads(line) if line.strip() else None
            if d and d['status'] == 'located':
                ring = [list(map(float, c)) for c in d['best']['corners']]
                feats.append(dict(type='Feature', geometry=dict(type='Polygon', coordinates=[ring + [ring[0]]]),
                                  properties=dict(id=d['id'], inliers=d['best']['inliers'], rival=d['second_inliers'],
                                                  region=d['region'], layer=d.get('layer'))))
        Path(a.geojson).write_text(json.dumps(dict(type='FeatureCollection', features=feats), ensure_ascii=False),
                                   encoding='utf-8')
        print(f'{len(feats)} footprints -> {a.geojson}')


if __name__ == '__main__':
    main()
