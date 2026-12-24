# 2. Panorama stitching

Stitches four images with SIFT or SURF features, own cross-check matching and RANSAC homographies.
See the [main README](../README.md#2-panorama-stitching) for the method and results.

## Run

```bash
# my own photos (included), SURF on grayscale images
python panorama.py data/my_photos/P4.jpg data/my_photos/P3.jpg data/my_photos/P2.jpg data/my_photos/P1.jpg \
    --name my_photos --detectors surf --gray --sizes 350 550 800

# the course's yard images (not included), SIFT and SURF
python panorama.py data/yard_house/yard-house-05.png data/yard_house/yard-house-04.png \
    data/yard_house/yard-house-03.png data/yard_house/yard-house-02.png --name yard
```

Panoramas are saved in `results/`. Each stitch takes 10–40 s, because the matcher is plain Python/NumPy.

**SURF** is patented and not part of current OpenCV builds; without it the script runs SIFT only. To run SURF:

```bash
# Python 3.7
pip install "opencv-contrib-python==3.4.2.17" "numpy<1.22"
```

## Data

`data/my_photos/` contains my own 4 photos. The yard images were provided by the course and are not included.
