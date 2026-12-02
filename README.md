# iss-photo-georef

Automatic footprint georeferencing of hand-held photos taken from the International Space Station,
using only the photo time, camera, focal length and a free-text caption.
Автоматическая привязка ручных снимков с МКС по времени съёмки, камере, фокусному расстоянию и подписи
(описание на русском — ниже).

© 2026 Пуреховский Андрей Жоржевич (Andrey Purekhovsky). MIT License.

## Method

1. **Where to look.** The ISS sub-satellite point at photo time is propagated with SGP4 from a TLE
   history (NORAD 25544). Footprint centres of oblique hand-held photos lie 70–490 km from it, so the
   search area is a 560 km circle intersected with the region named in the caption (keyword table,
   `examples/regions_kyrgyzstan.json`). A frame of the same pass that is already located
   (same camera ≤ 600 s, any camera ≤ 120 s) narrows the area to 120 km + 7.5 km/s × Δt.
2. **Scale.** Nadir footprint width = altitude × sensor width / focal length; slant-range buckets
   ×1.0/1.3/1.7/2.2 by distance from the sub-point; the reference zoom (7–14) is chosen from it.
3. **Matching.** Reference: EOX Sentinel-2 cloudless mosaic (Web Mercator tiles, 1024 px windows,
   512 px stride). DISK keypoints (kornia) + LightGlue on GPU; the photo is resized to 250–1000 px and
   tried in 8 rotations (45° step). A coarse screen with the 1024 strongest keypoints over all windows is
   followed by full matching of the top-K windows and a MAGSAC homography (4 px).
4. **Acceptance.** ≥ 20 inliers; best ≥ 1.5 × the best rival more than 10 km away; RMS ≤ 4 reference px;
   inliers span ≥ 10 % of the photo; convex footprint with 0.2–15 × the expected area; centre inside the
   caption region and ≤ 660 km from the sub-point.
5. **Review.** `issgeoref.overlay` warps each located photo onto the mosaic (60 % transparency) for a
   yes/no check by an expert; a random sample plus the weakest matches is enough.

## Results on a real collection

817 hand-held ISS photos of Kyrgyzstan (2005–2016, Nikon D1X–D4, 28–1200 mm):

- 582 footprints (71 %), of them 488 found automatically in about 12 h on one laptop GPU
  (RTX 5070 Ti, ~30 s per photo), median 216 tie points per photo;
- validation sample of 30 frames with known footprints: 23 found, none of them wrong; IoU 0.80–0.99; centre error ≤ 2.5 km (one 7.7 km);
- expert review of small samples: 10 random — all correct; 23 weakest — 22 correct;
- not located: cloud-covered frames, frames outside the study area, and wide-angle (80–100 mm) views of
  whole lakes that have too little fine detail; these need manual tie points.

Limitation: one homography per photo — corners are right, but the interior of a very oblique wide frame
can be shifted by kilometres; extremely oblique frames reach the horizon.

## Install

```
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended (CPU works, but is slow). Weights of DISK (`depth`) and
LightGlue (`disk`) are downloaded on first run, or loaded from `--weights-dir`
(`disk_depth-save.pth`, `disk_lightglue.pth`).

## Inputs

- `frames.csv` — `id,image,datetime_utc,camera,focal_mm[,focal35,sensor_mm],caption`
  (`examples/frames_template.csv`; time in UTC, `YYYY:MM:DD HH:MM:SS` or ISO).
- ISS TLE history — download it yourself (e.g. Space-Track, NORAD 25544, 2-line text); TLE data are not
  redistributed here.
- Regions JSON with caption keywords — see `examples/regions_kyrgyzstan.json`.
- Optional `known.geojson` with already known footprints (property `id`) — seeds for the search and the
  ground truth for `--mode validate`.

## Run

```
# check accuracy on frames with known footprints
python -m issgeoref.locate --frames frames.csv --images-root photos --tle iss.tle \
    --regions examples/regions_kyrgyzstan.json --anchors known.geojson --mode validate --out validate.jsonl

# locate everything else (resumable; rerun continues)
python -m issgeoref.locate --frames frames.csv --images-root photos --tle iss.tle \
    --regions examples/regions_kyrgyzstan.json --anchors known.geojson --out run.jsonl --geojson located.geojson

# retry the rest with another mosaic year / scale, more windows and more time
python -m issgeoref.locate ... --out run2.jsonl --previous run.jsonl --layer 2018 --scale-mult 1.4 --topk 12 --max-sec 600

# sheets for expert review
python -m issgeoref.overlay --frames frames.csv --images-root photos --results run.jsonl --out check --n 25
python -m issgeoref.overlay --frames frames.csv --images-root photos --results run.jsonl --out check-weak --weakest --n 25
```

Rerunning with the same `--out` continues where it stopped; a retry writes a new file and lists earlier
ones in `--previous`, so their located frames are skipped and serve as seeds.

## Data and licences

- Reference tiles: Sentinel-2 cloudless — https://s2maps.eu by EOX IT Services GmbH (contains modified
  Copernicus Sentinel data), CC BY-NC-SA 4.0: non-commercial use, attribution required. Tiles are cached
  locally and are not part of this repository.
- DISK: Tyszkiewicz et al., NeurIPS 2020 (cvlab-epfl/disk); check the licence of the pretrained weights
  in that repository before commercial use. LightGlue: Lindenberger et al., ICCV 2023
  (cvg/LightGlue, Apache-2.0).
- No photos, TLE files or catalogues are included.

---

## Кратко по-русски

Скрипт находит, где на земле лежит ручной снимок с МКС, если известны только время съёмки, камера,
фокусное расстояние и подпись. Район поиска задают орбита МКС (TLE, SGP4) и ключевые слова подписи,
опора — безоблачная мозаика Sentinel-2 cloudless, сопоставление — нейросети DISK и LightGlue с
гомографией MAGSAC, приёмка — набор геометрических проверок, итог — контуры кадров в GeoJSON и
наложения для проверки экспертом. На 817 снимках Кыргызстана получено 582 контура (71 %), 488 из них
автоматически примерно за 12 часов на одной видеокарте; на выборке из 30 эталонных кадров найдено 23,
среди них ни одной ошибочной привязки; ошибка центра обычно не больше 2,5 км.
