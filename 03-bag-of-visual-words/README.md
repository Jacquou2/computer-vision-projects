# 3. Bag of Visual Words classification

SIFT + K-means vocabulary + own BoVW descriptor, classified with own k-NN and one-vs-all SVMs.
See the [main README](../README.md#3-bag-of-visual-words-classification) for the method and results.

## Run

```bash
python run_bow.py --reuse                   # submitted vocabulary: 82.7% SVM, 71.2% k-NN
python run_bow.py                           # build a new vocabulary (50 words)
python run_bow.py --words 20 --k 20 --kernel rbf
```

`vocabulary.npy`, `index.npy` and `index_paths.txt` are the vocabulary and training descriptors of the submitted
run; `--reuse` loads them and reproduces the reported accuracy exactly. A new run overwrites them. OpenCV's K-means
initialisation differs between versions and platforms, so a new vocabulary gives slightly different results
(e.g. 80.8% SVM and 63.5% k-NN with OpenCV 4.5 on Linux).

## Data

A subset of [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) provided by the course: 482 training and
52 test images in 5 class folders.

```
data/
  imagedb/        145.motorbikes-101/  178.school-bus/  224.touring-bike/  251.airplanes-101/  252.car-side-101/
  imagedb_test/   (same 5 folders)
```
