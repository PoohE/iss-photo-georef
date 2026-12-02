"""ISS sub-satellite point at photo time from a TLE history file.

Download the TLE history yourself (e.g. Space-Track, NORAD 25544, saved as plain 2-line text);
TLE data are not redistributed with this repository.
"""
import bisect
import math

from sgp4.api import Satrec, jday


class Track:
    def __init__(self, tle_path):
        lines = [x for x in open(tle_path, encoding='utf-8').read().splitlines() if x.startswith(('1 ', '2 '))]
        self.sats, self.epochs = [], []
        for l1, l2 in zip(lines[0::2], lines[1::2]):
            s = Satrec.twoline2rv(l1, l2)
            self.sats.append(s)
            self.epochs.append(s.jdsatepoch + s.jdsatepochF)
        order = sorted(range(len(self.epochs)), key=self.epochs.__getitem__)
        self.sats = [self.sats[i] for i in order]
        self.epochs = [self.epochs[i] for i in order]

    def subpoint(self, t):
        """t: naive datetime in UTC -> (lon, lat, altitude_km) or None."""
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
        i = bisect.bisect_left(self.epochs, jd + fr)
        cands = [k for k in (i - 1, i) if 0 <= k < len(self.sats)]
        if not cands:
            return None
        k = min(cands, key=lambda k: abs(self.epochs[k] - jd - fr))
        if abs(self.epochs[k] - jd - fr) > 3:  # no TLE within 3 days
            return None
        e, r, _ = self.sats[k].sgp4(jd, fr)
        if e:
            return None
        # TEME -> ECEF via GMST (km-level accuracy is enough for a search window)
        d = jd + fr - 2451545.0
        gmst = math.radians((280.46061837 + 360.98564736629 * d + 0.000387933 * (d / 36525) ** 2) % 360)
        x = r[0] * math.cos(gmst) + r[1] * math.sin(gmst)
        y = -r[0] * math.sin(gmst) + r[1] * math.cos(gmst)
        lon = math.degrees(math.atan2(y, x))
        lat = math.degrees(math.atan2(r[2], math.hypot(x, y) * (1 - 0.00669438)))
        return lon, lat, math.sqrt(x * x + y * y + r[2] ** 2) - 6371.0


def dist_km(a, b):
    la = math.radians((a[1] + b[1]) / 2)
    return math.hypot((a[0] - b[0]) * 111.32 * math.cos(la), (a[1] - b[1]) * 110.57)
