"""Visual check sheets: each located photo warped onto the reference mosaic (60 % transparency).

Run: python -m issgeoref.overlay --frames frames.csv --images-root photos --results run.jsonl --out check/ [--n 25]
Writes check/NN_<id>.jpg and check/check.csv (column "ok" is for the reviewer: yes/no + comment).
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .tiles import EOX, TileSource, ll2px

MAXPX = 2600


def render(photo, corners, tiles, z, alpha):
    H0, W0 = photo.shape[:2]
    while True:
        pts = np.array([ll2px(lon, lat, z) for lon, lat in corners])
        span = (pts.max(0) - pts.min(0)).max()
        if span * 1.3 <= MAXPX or z <= 6:
            break
        z -= 1
    m = span * 0.15
    (x0, y0), (x1, y1) = pts.min(0) - m, pts.max(0) + m
    ref = tiles.mosaic(z, int(x0), int(y0), int(x1 - x0), int(y1 - y0), color=True)
    dst = (pts - [int(x0), int(y0)]).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [W0, 0], [W0, H0], [0, H0]]), dst)
    size = (ref.shape[1], ref.shape[0])
    warped = cv2.warpPerspective(photo, Hm, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((H0, W0), 255, np.uint8), Hm, size) > 0
    out = ref.copy()
    out[mask] = (ref[mask] * (1 - alpha) + warped[mask] * alpha).astype(np.uint8)
    cv2.polylines(out, [dst.astype(np.int32)], True, (0, 230, 255), 2)
    s = min(1.0, 1400 / max(out.shape[:2]))
    return cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--images-root', default='.')
    ap.add_argument('--results', required=True, help='JSON lines from issgeoref.locate')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=25, help='random sample size (0 = all)')
    ap.add_argument('--weakest', action='store_true', help='take the weakest matches instead of a random sample')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--alpha', type=float, default=0.4, help='photo opacity (0.4 = 60 %% transparency)')
    ap.add_argument('--layer', default='2020')
    ap.add_argument('--tiles-cache', default='tiles-cache')
    a = ap.parse_args()
    frames = {r['id']: r for r in csv.DictReader(open(a.frames, encoding='utf-8-sig'))}
    res = {}
    for line in Path(a.results).read_text(encoding='utf-8').splitlines():
        d = json.loads(line) if line.strip() else None
        if d and d['status'] == 'located':
            res[d['id']] = d
    ids = sorted(res)
    if a.weakest:
        ids.sort(key=lambda i: res[i]['best']['inliers'] / max(1, res[i]['second_inliers']))
    else:
        random.Random(a.seed).shuffle(ids)
    if a.n:
        ids = ids[:a.n]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = TileSource(EOX.format(year=a.layer), Path(a.tiles_cache) / a.layer)
    rows = []
    for k, i in enumerate(ids, 1):
        d, b = res[i], res[i]['best']
        photo = cv2.imdecode(np.fromfile(str(Path(a.images_root) / frames[i]['image']), np.uint8), cv2.IMREAD_COLOR)
        img = render(photo, b['corners'], tiles, b['z'], a.alpha)
        label = f"{k:02d} {i}  inliers={b['inliers']} rival={d['second_inliers']}"
        cv2.rectangle(img, (0, 0), (min(img.shape[1], 12 * len(label)), 30), (0, 0, 0), -1)
        cv2.putText(img, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        fn = out / f'{k:02d}_{Path(str(i)).name}.jpg'
        cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(fn))
        rows.append(dict(n=k, file=fn.name, id=i, inliers=b['inliers'], rival=d['second_inliers'], ok=''))
        print(fn.name, flush=True)
    if rows:
        with open(out / 'check.csv', 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
