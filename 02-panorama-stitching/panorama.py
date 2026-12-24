"""Panorama stitching with SIFT / SURF features, own cross-check matching and RANSAC homographies.

Four images are stitched one after the other: each new image is warped onto the panorama built so far.

Matching (own implementation, no cv2.BFMatcher):
  1. For every descriptor of image 1, find the nearest descriptor in image 2 (L1 distance) and keep
     the match only if it passes the ratio test against the second nearest.
  2. Do the same from image 2 to image 1.
  3. Keep only the pairs found in both directions (cross-checking).

Usage:
    python panorama.py data/yard_house/yard-house-05.png data/yard_house/yard-house-04.png data/yard_house/yard-house-03.png data/yard_house/yard-house-02.png --name yard
    python panorama.py data/my_photos/P4.jpg data/my_photos/P3.jpg data/my_photos/P2.jpg data/my_photos/P1.jpg --name my_photos --detectors surf --gray --sizes 350 550 800
"""
import argparse
import os

import cv2
import numpy as np

# SIFT is in the main OpenCV package since 4.4; SURF is patented and only exists in
# opencv-contrib builds with the non-free modules (e.g. opencv-contrib-python==3.4.2.17).
sift = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.xfeatures2d_SIFT.create()
try:
    surf = cv2.xfeatures2d_SURF.create()
except (AttributeError, cv2.error):
    surf = None

RATIO = 0.75  # ratio test threshold (Lowe); 0.5 kept too few matches for the later stitches


def match(d1, d2):
    n1 = d1.shape[0]
    n2 = d2.shape[0]

    matches = []
    for i in range(n1):
        fv = d1[i, :]
        diff = d2 - fv
        diff = np.abs(diff)
        distances = np.sum(diff, axis=1)

        i2 = np.argmin(distances)
        mindist2 = distances[i2]

        distances[i2] = np.inf

        i3 = np.argmin(distances)
        mindist3 = distances[i3]

        if mindist2 / mindist3 < RATIO:
            matches.append([i, i2, mindist2])

    return matches

def CrossMatching(desc1, desc2):
    Mf = match(desc1[1], desc2[1])
    Mb = match(desc2[1], desc1[1])
    CrMatching = []

    for i in range(0, len(Mf)):
        for j in range(0, len(Mb)):
            if Mf[i][0] == Mb[j][1] and Mf[i][1] == Mb[j][0]:
                CrMatching.append(cv2.DMatch(Mf[i][0], Mf[i][1], Mf[i][2]))
    return CrMatching

def ConnectSift (img1,img2,d):
    kp1 = sift.detect(img1)
    desc1 = sift.compute(img1, kp1)

    kp2 = sift.detect(img2)
    desc2 = sift.compute(img2, kp2)

    matches = CrossMatching(desc1, desc2)  # own cross-check matching (instead of cv2.BFMatcher)

    img_pt1 = []
    img_pt2 = []
    for x in matches:
        img_pt1.append(kp1[x.queryIdx].pt)
        img_pt2.append(kp2[x.trainIdx].pt)
    img_pt1 = np.array(img_pt1)
    img_pt2 = np.array(img_pt2)

    M, mask = cv2.findHomography(img_pt2, img_pt1, cv2.RANSAC)

    img12 = cv2.warpPerspective(img2, M, (img1.shape[1] + d, img1.shape[0] + d))
    img12[0: img1.shape[0], 0: img1.shape[1]] = img1

    return img12

def ConnectSurf (img1,img2,d):
    kp1 = surf.detect(img1)
    desc1 = surf.compute(img1, kp1)

    kp2 = surf.detect(img2)
    desc2 = surf.compute(img2, kp2)

    matches = CrossMatching(desc1, desc2)  # own cross-check matching (instead of cv2.BFMatcher)

    img_pt1 = []
    img_pt2 = []
    for x in matches:
        img_pt1.append(kp1[x.queryIdx].pt)
        img_pt2.append(kp2[x.trainIdx].pt)
    img_pt1 = np.array(img_pt1)
    img_pt2 = np.array(img_pt2)

    M, mask = cv2.findHomography(img_pt2, img_pt1, cv2.RANSAC)

    img12 = cv2.warpPerspective(img2, M, (img1.shape[1] + d, img1.shape[0] + d))
    img12[0: img1.shape[0], 0: img1.shape[1]] = img1

    return img12


def main():
    parser = argparse.ArgumentParser(description="Stitch 4 images into a panorama.")
    parser.add_argument("images", nargs=4, help="the 4 images in stitching order (the first one is the base image)")
    parser.add_argument("--name", default="panorama", help="name used for the output files")
    parser.add_argument("--detectors", nargs="+", default=["sift", "surf"], choices=["sift", "surf"])
    parser.add_argument("--sizes", nargs=3, type=int, default=[400, 900, 1500],
                        help="extra canvas width/height added at each of the 3 stitching steps")
    parser.add_argument("--gray", action="store_true", help="convert the images to grayscale first")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    imgs = [cv2.imread(p) for p in args.images]
    if args.gray:
        imgs = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
    os.makedirs(args.output, exist_ok=True)

    for det in args.detectors:
        if det == "surf" and surf is None:
            print("SURF is not available in this OpenCV build, skipping (see README).")
            continue
        connect = ConnectSift if det == "sift" else ConnectSurf
        pano = imgs[0]
        for img, d in zip(imgs[1:], args.sizes):
            pano = connect(pano, img, d)
        out = os.path.join(args.output, args.name + "_" + det + ".png")
        cv2.imwrite(out, pano)
        print("saved", out)


if __name__ == "__main__":
    main()
