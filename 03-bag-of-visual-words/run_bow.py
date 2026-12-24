"""Train and evaluate the Bag of Visual Words classifier (k-NN and one-versus-all SVM).

Usage:
    python run_bow.py                         # 50 visual words, k = 10, chi-squared SVM kernel
    python run_bow.py --words 20 --k 20 --kernel rbf
    python run_bow.py --reuse                 # reuse vocabulary.npy / index.npy from a previous run
"""
import argparse
import os

import cv2 as cv
import numpy as np

import bow

KERNELS = {"linear": cv.ml.SVM_LINEAR, "rbf": cv.ml.SVM_RBF, "chi2": cv.ml.SVM_CHI2,
           "inter": cv.ml.SVM_INTER, "sigmoid": cv.ml.SVM_SIGMOID, "poly": cv.ml.SVM_POLY}


def statistics(results, labels, name):
    """Accuracy per class and in total, in percent."""
    results, labels = np.asarray(results), np.asarray(labels)
    print("\n" + name + " results:\n=================")
    for i, cname in enumerate(bow.CLASS_NAMES):
        mask = labels == i + 1
        print("%-13s %6.2f %%" % (cname + ":", 100 * np.mean(results[mask] == labels[mask])))
    print("-----------------\nTotal:        %6.2f %%" % (100 * np.mean(results == labels)))


def main():
    parser = argparse.ArgumentParser(description="Bag of Visual Words classification on 5 Caltech-256 classes.")
    parser.add_argument("--train", default=os.path.join("data", "imagedb"))
    parser.add_argument("--test", default=os.path.join("data", "imagedb_test"))
    parser.add_argument("--words", type=int, default=50, help="vocabulary size (K-means clusters)")
    parser.add_argument("--k", type=int, default=10, help="number of neighbours for k-NN")
    parser.add_argument("--kernel", default="chi2", choices=sorted(KERNELS))
    parser.add_argument("--reuse", action="store_true", help="load the vocabulary and index of a previous run")
    args = parser.parse_args()

    if args.reuse:
        vocabulary = bow.load_vocabulary()
        img_paths, bow_descs = bow.load_index()
    else:
        vocabulary = bow.create_vocabulary(bow.class_folders(args.train), args.words)
        img_paths, bow_descs = bow.create_index(bow.class_folders(args.train), vocabulary)
    train_labels = bow.labels_from_paths(img_paths)

    print("Training the SVMs (%s kernel)..." % args.kernel)
    bow.SVM_train_all(bow_descs, train_labels, KERNELS[args.kernel])

    test_paths = []
    for folder in bow.class_folders(args.test):
        test_paths += [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
    test_labels = bow.labels_from_paths(test_paths)

    knn_results = [bow.knn(p, bow_descs, train_labels, vocabulary, args.k)[0] for p in test_paths]
    svm_results = [bow.SVMpredict(p, vocabulary) for p in test_paths]

    statistics(knn_results, test_labels, "k-NN (k = %d)" % args.k)
    statistics(svm_results, test_labels, "SVM (%s kernel)" % args.kernel)


if __name__ == "__main__":
    main()
