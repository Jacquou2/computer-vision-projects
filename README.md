# Computer Vision Projects

Four projects from the Computer Vision course at Democritus University of Thrace (2021–22), from classical image
processing to deep learning. Several core steps are implemented from scratch instead of using the OpenCV
functions: a median filter, cross-check feature matching, the Bag of Visual Words descriptor and k-NN.

| # | Project | Methods | Result |
|---|---|---|---|
| 1 | [Document layout analysis](01-document-layout-analysis) | own median filter, thresholding, morphology, connected components, integral image | text regions and word counts found in all 5 documents, with and without noise |
| 2 | [Panorama stitching](02-panorama-stitching) | SIFT, SURF, own cross-check matching, RANSAC homography | panoramas from 4 images |
| 3 | [Bag of Visual Words classification](03-bag-of-visual-words) | SIFT, K-means vocabulary, own BoVW descriptor, own k-NN, one-vs-all SVMs | **82.7%** test accuracy (SVM, χ² kernel) |
| 4 | [CNN vs transfer learning](04-cnn-vs-transfer-learning) | Keras/TensorFlow CNN from scratch, VGG16 fine-tuning | **88.5%** own CNN, **98.1%** VGG16 |

Projects 3 and 4 use the same 5 classes of Caltech-256 (motorbikes, school bus, touring bike, airplanes,
car side), so they compare classical features with deep learning on the same data.

## 1. Document layout analysis

Finds the text regions of scanned documents (paragraphs, titles, page numbers), draws a numbered box around each
one and measures it: text pixels, box area, number of words, and the mean grey level, computed with an
**integral image** so its cost does not depend on the size of the region.

Steps: own 3×3 **median filter** against salt-and-pepper noise → threshold → dilation with a large rectangle to
merge text into regions → connected components → per-region dilation scaled to the letter height, to merge
letters into words → connected components again to count words.

<p align="center">
  <img src="images/doc_2_noise_input.jpg" width="300" alt="Scanned page with salt-and-pepper noise">
  <img src="images/doc_2_noise_regions.jpg" width="300" alt="Detected text regions">
</p>

The same 10 regions are found in the noisy and the clean version of the page above, and on all 5 test documents
the word counts with and without noise differ by about 1% at most (e.g. 1,134 vs 1,130 words).

## 2. Panorama stitching

Stitches four photos into a panorama: SIFT or SURF keypoints → **own cross-check matching** → homography with
RANSAC → warp each new image onto the panorama built so far.

The matcher finds, for every descriptor, its nearest neighbour in the other image (L1 distance), keeps it only if
it passes a **ratio test** against the second nearest, does the same in the opposite direction, and keeps the pairs
found both ways. It returns fewer matches than OpenCV's brute-force cross-check matcher, but far cleaner ones:
93% of its matches survive RANSAC on the first image pair, against 39% for OpenCV's.

![Panorama of the yard images with SIFT](images/panorama_yard_sift.jpg)
![Panorama of my own photos with SURF](images/panorama_my_photos_surf.jpg)

The ratio threshold matters: with 0.5, SURF kept too few correct matches for the last image (36) and placed it
wrongly; with 0.75 (Lowe's usual value) the panorama lines up.

![SURF panorama, last image with ratio 0.5 and 0.75](images/surf_ratio_comparison.jpg)

## 3. Bag of Visual Words classification

Classifies images into 5 classes: SIFT descriptors → **K-means** visual vocabulary (50 words) → **own BoVW
histogram** per image → **own k-NN** (ties broken by the smallest summed distance) and **one-vs-all SVMs**
(one per class, the most confident SVM wins).

| Class | k-NN (k = 10) | SVM (χ² kernel) |
|---|---|---|
| Motorbikes | 30.0% | 60.0% |
| School bus | 77.8% | 77.8% |
| Touring bike | 81.8% | 90.9% |
| Airplanes | 100% | 100% |
| Car side | 63.6% | 81.8% |
| **Total** | **71.2%** | **82.7%** |

The parameter study in the report found 50 words best overall and the χ² kernel best among the SVM kernels;
the linear kernel was the weakest, and the sigmoid kernel labelled every image as a car. Motorbikes are the
hardest class: the training images are very similar to each other and many have a white background, so many
SIFT keypoints fall on the edge between bike and background instead of on the bike itself.

## 4. CNN vs transfer learning

Two Keras/TensorFlow networks on the same 5 classes (388 training, 94 validation, 52 test images), trained on
Google Colab:

* **CNN from scratch:** four 5×5 convolution layers (16 filters), max pooling, a 100-unit dense layer; about
  1.3 M parameters. **88.5% test accuracy.**
* **VGG16 transfer learning:** ImageNet weights, last convolution block fine-tuned, new 300-unit dense head.
  **98.1% test accuracy** (51 of 52 images), best validation loss after 3 epochs.

Pre-trained features beat the network trained from scratch on this small dataset (388 training images), and both
clearly beat the Bag of Visual Words classifier of project 3 (82.7%) on the same classes.

The submitted VGG16 version reached 99% validation but only 71% test accuracy: the test images were preprocessed
differently from the training images (`rescale=1./255` instead of `vgg16.preprocess_input`), so the network saw
inputs at test time unlike anything it was trained on. With the test preprocessing fixed it reaches 98.1%.

## Running the code

```bash
pip install -r requirements.txt
```

Each project folder has its own README with the commands and where to put the data. The datasets are not
included: they were provided by the course, and the image data comes from
[Caltech-256](https://data.caltech.edu/records/nyy15-4j048). My own photos for project 2 are included.

The code was tested with OpenCV 4.5 (projects 1 and 3) and OpenCV 3.4.2 (project 2, which needs SURF).

## Built with

Python · OpenCV · NumPy · TensorFlow / Keras · Google Colab
