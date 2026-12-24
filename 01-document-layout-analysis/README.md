# 1. Document layout analysis

Detects the text regions of scanned documents and measures each one (text pixels, box area, words, mean grey
level). See the [main README](../README.md#1-document-layout-analysis) for the method and results.

## Run

```bash
python document_layout.py data/*_noise.png          # annotated images are saved in results/
python document_layout.py data/1_noise.png --show   # also show the result in a window
python document_layout.py data/1_noise.png --opencv-median   # cv2.medianBlur instead of the own filter
```

The own median filter is plain Python, so it takes about 10–60 s per page (depending on the computer).
It gives exactly the same regions and word counts as `cv2.medianBlur`.

## Data

The scanned documents (`1_original.png` … `5_original.png` and the versions with salt-and-pepper noise,
`1_noise.png` … `5_noise.png`) were provided by the course and are not included. Put them in `data/`.
