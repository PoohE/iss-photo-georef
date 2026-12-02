"""Web Mercator (EPSG:3857) reference tiles with an on-disk cache."""
import concurrent.futures as cf
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# EOX Sentinel-2 cloudless (CC BY-NC-SA 4.0, attribution: "Sentinel-2 cloudless - https://s2maps.eu
# by EOX IT Services GmbH (Contains modified Copernicus Sentinel data <year>)"). Years 2018-2024.
EOX = 'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-{year}_3857/default/g/{{z}}/{{y}}/{{x}}.jpg'
USER_AGENT = 'iss-photo-georef/1.0'


def ll2px(lon, lat, z):
    n = 256 * 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def px2ll(x, y, z):
    n = 256 * 2 ** z
    return x / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def gsd(z, lat):
    return 156543.03392 * math.cos(math.radians(lat)) / 2 ** z


class TileSource:
    def __init__(self, url, cache_dir, threads=12):
        self.url, self.cache = url, Path(cache_dir)
        self.pool = cf.ThreadPoolExecutor(threads)

    def fetch(self, z, x, y):
        p = self.cache / str(z) / str(x) / f'{y}.jpg'
        if p.exists() and p.stat().st_size > 0:
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(self.url.format(z=z, x=x, y=y), headers={'User-Agent': USER_AGENT})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                tmp = p.with_suffix('.tmp')
                tmp.write_bytes(data)
                tmp.replace(p)
                return p
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return None

    def mosaic(self, z, x0, y0, w, h, color=False):
        """Image w x h px whose top-left corner is global pixel (x0, y0) at zoom z (tile-aligned or not)."""
        tx0, ty0 = int(x0 // 256), int(y0 // 256)
        tx1, ty1 = int((x0 + w - 1) // 256), int((y0 + h - 1) // 256)
        shape = ((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256) + ((3,) if color else ())
        img = np.zeros(shape, np.uint8)
        jobs = {(i, j): self.pool.submit(self.fetch, z, i, j) for i in range(tx0, tx1 + 1) for j in range(ty0, ty1 + 1)}
        flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
        for (i, j), f in jobs.items():
            p = f.result()
            t = cv2.imdecode(np.fromfile(str(p), np.uint8), flag) if p else None
            if t is not None:
                img[(j - ty0) * 256:(j - ty0 + 1) * 256, (i - tx0) * 256:(i - tx0 + 1) * 256] = t
        ox, oy = int(x0 - tx0 * 256), int(y0 - ty0 * 256)
        return img[oy:oy + h, ox:ox + w]
