"""Document layout analysis: detect the text regions of a scanned document.

For every region the script draws a numbered bounding box and prints
  a. the number of text (dark) pixels,
  b. the area of the bounding box,
  c. the number of words,
  d. the mean grey level inside the bounding box, computed with an integral image
     so the cost does not depend on the size of the region.

Noise is removed with an own implementation of a 3x3 median filter (medianfilter below).

Usage:
    python document_layout.py data/*_noise.png
    python document_layout.py data/1_noise.png --show
    python document_layout.py data/1_noise.png --opencv-median   # compare with cv2.medianBlur
"""
import argparse
import glob
import os
import cv2
import numpy as np
import statistics


def ergasia(filename, fnum, use_opencv_median=False):
    image = cv2.imread(filename, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    SubRegImage = image  # To store final result

    rws = img.shape[0]
    clms = img.shape[1]

    def medianfilter(img):
        median = np.ones((rws, clms), "uint8")

        for i in range (0, rws):
            for j in range (0, clms):
                if i==0 and j in range(1,clms-1):
                    a = [img[i, j], img[i, j + 1], img[i, j - 1],img[i + 1, j], img[i + 1, j + 1], img[i + 1, j - 1]]
                    a.sort()
                    median[i, j] = statistics.mean([a[2],a[3]])
                elif i==rws-1 and j in range(1,clms-1):
                    a = [img[i, j], img[i, j + 1], img[i, j - 1], img[i - 1, j], img[i - 1, j + 1], img[i - 1, j - 1]]
                    a.sort()
                    median[i, j] = statistics.mean([a[2],a[3]])
                elif i in range(1,rws-1) and j==0:
                    a = [img[i, j], img[i, j + 1], img[i + 1, j], img[i + 1, j + 1], img[i - 1, j], img[i - 1, j + 1]]
                    a.sort()
                    median[i, j] = statistics.mean([a[2],a[3]])
                elif i in range(1, rws - 1) and j == clms - 1:
                    a = [img[i, j], img[i, j - 1], img[i + 1, j], img[i + 1, j - 1], img[i - 1, j], img[i - 1, j - 1]]
                    a.sort()
                    median[i, j] = statistics.mean([a[2],a[3]])
                elif i in range(1,rws-1) and j in range(1,clms-1):
                    a = [img[i, j], img[i, j + 1], img[i, j - 1], img[i + 1, j], img[i + 1, j + 1], img[i + 1, j - 1],
                         img[i - 1, j], img[i - 1, j + 1], img[i - 1, j - 1]]
                    a.sort()
                    median[i,j]=a[4]
        # Corners: median of the pixel and its 3 neighbours
        for (i, j, di, dj) in [(0, 0, 1, 1), (0, clms - 1, 1, -1), (rws - 1, 0, -1, 1), (rws - 1, clms - 1, -1, -1)]:
            a = [img[i, j], img[i + di, j], img[i, j + dj], img[i + di, j + dj]]
            a.sort()
            median[i, j] = statistics.mean([a[1], a[2]])
        return median

    # Median filter (own implementation; cv2.medianBlur only for comparison)
    if use_opencv_median:
        median = cv2.medianBlur(img, 3)
    else:
        median = medianfilter(img)

    # Threshold
    ret, imgthr = cv2.threshold(median, 160, 255, cv2.THRESH_BINARY_INV)

    # # Adaptive Threshold
    # imgthr =  cv2.adaptiveThreshold(median, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 3, 3)

    width = 28
    heigth = 38
    strel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, heigth))
    dilate = cv2.morphologyEx(imgthr, cv2.MORPH_DILATE, strel)

    #Connected Components to detect Subregions
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilate, 4, cv2.CV_32S)
    subregWpx = [0]  # White pixels in each subregion
    subregBB = [0]  #Total pixels in each subregion
    num=0  # To prevent small components to be considered as subregions
    xo=[0]  # Lists to store Connected Component Stats
    yo=[0]
    wo=[0]
    ho=[0]
    areao=[0]
    for i in range(1,num_labels):
        xo.append(stats[i, cv2.CC_STAT_LEFT])
        yo.append(stats[i, cv2.CC_STAT_TOP])
        wo.append(stats[i, cv2.CC_STAT_WIDTH])
        ho.append(stats[i, cv2.CC_STAT_HEIGHT])
        areao.append(stats[i, cv2.CC_STAT_AREA])
        imgi = imgthr[yo[i-num]:yo[i-num] + ho[i-num], xo[i-num]:xo[i-num] + wo[i-num]]  # Store subregion
        if wo[i-num] >60 and ho[i-num] >38:
            subregWpx.append(np.sum(imgi == 255))  # Find White pixels in each subregion
            cv2.rectangle(SubRegImage, (xo[i-num], yo[i-num]), (xo[i-num] + wo[i-num], yo[i-num] + ho[i-num]), (0, 0, 255), 3)
            SubRegImage = cv2.putText(SubRegImage, str(i-num), (xo[i-num] + 10, yo[i-num] + 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3, cv2.LINE_AA)
            subregBB.append(imgi.size)  # Find total pixels in each subregion
        elif wo[i-num] <=60 or ho[i-num] <=38:
            xo.pop(i-num)
            yo.pop(i-num)
            wo.pop(i-num)
            ho.pop(i-num)
            areao.pop(i-num)
            num=num+1
    num_labels=num_labels-num

    #Connected Components to find average letter height in each region
    AreaComp = np.zeros(num_labels)  # Total area components
    TotalHeight = np.zeros(num_labels)  # Sum of components' height in each subregion
    num_labels2, labels2, stats2, centroids2 = cv2.connectedComponentsWithStats(imgthr, 4, cv2.CV_32S)
    for i in range(1,num_labels2):
        x = stats2[i, cv2.CC_STAT_LEFT]
        y = stats2[i, cv2.CC_STAT_TOP]
        w = stats2[i, cv2.CC_STAT_WIDTH]
        h = stats2[i, cv2.CC_STAT_HEIGHT]
        area = stats2[i, cv2.CC_STAT_AREA]
        if area > 100:
            for j in range(1,num_labels):
                if x in range(xo[j],xo[j] + wo[j]) and y in range(yo[j],yo[j] + ho[j]):
                    AreaComp[j]= AreaComp[j] + 1
                    TotalHeight[j]= TotalHeight[j] + h

    # Dilate each region according to average height
    imgsub = imgthr
    for i in range(1,num_labels):
        if AreaComp[i]>0:
            if TotalHeight[i]/AreaComp[i] >= 30:
                wid = 5 + int(TotalHeight[i] / AreaComp[i] / 3)
                hei = 5
            elif TotalHeight[i]/AreaComp[i] < 30:
                wid = 4+int(TotalHeight[i] / AreaComp[i] / 6)
                hei = 3
        elif AreaComp[i] == 0:
            wid = 5
            hei = 3
        imgsub[yo[i]:(yo[i] + ho[i]),xo[i]:(xo[i] + wo[i])] = cv2.dilate(imgsub[yo[i]:(yo[i] + ho[i]),xo[i]:(xo[i] + wo[i])], np.ones((hei, wid), np.uint8))

    # Connected components to count words in dilated image
    num_labels3, labels3, stats3, centroids3 = cv2.connectedComponentsWithStats(imgsub, 4, cv2.CV_32S)
    words = np.zeros(num_labels)  # Words in each subregion
    for i in range(1,num_labels3):
        x = stats3[i, cv2.CC_STAT_LEFT]
        y = stats3[i, cv2.CC_STAT_TOP]
        w = stats3[i, cv2.CC_STAT_WIDTH]
        h = stats3[i, cv2.CC_STAT_HEIGHT]
        area = stats3[i, cv2.CC_STAT_AREA]
        if area > 300:
            for j in range(1, num_labels):
                if x in range(xo[j], xo[j] + wo[j]) and y in range(yo[j], yo[j] + ho[j]):
                    words[j]= words[j] + 1

    # Mean gray-level value in bounding box
    MeanGray = [0]
    inter = cv2.integral(img)
    for i in range(1,num_labels):
        A = inter[yo[i]-1,xo[i]-1]
        B = inter[yo[i]-1,xo[i]+wo[i]]
        C = inter[yo[i]-1+ho[i],xo[i]]
        D = inter[yo[i]+ho[i],xo[i]+wo[i]]
        GraySum = A-B-C+D
        SubRegPixels = subregBB[i]
        MeanGray.append(GraySum/SubRegPixels)

    # Print Results
    print("")
    print("--" + os.path.basename(filename) + "--")
    for i in range(1,num_labels):
        print("Region", i, "has", subregWpx[i], "black pixels,", subregBB[i], "pixels and",int(words[i]),"words, Mean gray-level value in bounding box:", MeanGray[i])

    return SubRegImage


def main():
    parser = argparse.ArgumentParser(description="Detect and measure the text regions of scanned documents.")
    parser.add_argument("images", nargs="*", help="document images (default: data/*_noise.png)")
    parser.add_argument("--output", default="results", help="folder for the annotated images")
    parser.add_argument("--opencv-median", action="store_true", help="use cv2.medianBlur instead of the own median filter")
    parser.add_argument("--show", action="store_true", help="also show the annotated images in a window")
    args = parser.parse_args()

    files = args.images or sorted(glob.glob(os.path.join("data", "*_noise.png")))
    if not files:
        parser.error("no images given and none found in data/")
    os.makedirs(args.output, exist_ok=True)

    for i, filename in enumerate(files):
        im = ergasia(filename, i, args.opencv_median)
        out = os.path.join(args.output, os.path.splitext(os.path.basename(filename))[0] + "_regions.png")
        cv2.imwrite(out, im)
        if args.show:
            cv2.namedWindow(out, cv2.WINDOW_NORMAL)
            cv2.imshow(out, im)
    if args.show:
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
