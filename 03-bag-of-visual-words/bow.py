"""Bag of Visual Words image classification (SIFT + K-means vocabulary).

Own implementations (the corresponding OpenCV classes were not allowed):
  * DescriptorExtractor: the BoVW histogram of an image (instead of cv.BOWImgDescriptorExtractor)
  * knn: k-nearest-neighbour classification (instead of cv.ml.KNearest); ties are broken by the
    smallest summed distance
One-versus-all classification trains one OpenCV SVM per class (SVM_train) and picks the class
whose SVM gives the most confident answer (SVMpredict).
"""
import json
import os

import cv2 as cv
import numpy as np

CLASSES = ["145.motorbikes-101", "178.school-bus", "224.touring-bike", "251.airplanes-101", "252.car-side-101"]
CLASS_NAMES = ["Motorbikes", "School bus", "Touring bike", "Airplane", "Car"]

# SIFT is in the main OpenCV package since 4.4 (cv.xfeatures2d_SIFT in older versions)
sift = cv.SIFT_create() if hasattr(cv, "SIFT_create") else cv.xfeatures2d_SIFT.create()


def class_folders(root):
    return [os.path.join(root, c) for c in CLASSES]


def labels_from_paths(paths):
    """Class number 1..5 for every image path (from the folder name)."""
    labels = []
    for p in paths:
        for i, c in enumerate(CLASSES):
            if c in p:
                labels.append(i + 1)
    return np.array(labels, np.int32)


def extract_local_features(path):
    img = cv.imread(path)
    kp = sift.detect(img)
    desc = sift.compute(img, kp)
    desc = desc[1]
    return desc


def create_vocabulary(train_folders,k):
    # Extract Database
    print('Extracting features...')
    train_descs = np.zeros((0, 128))
    for folder in train_folders:
        files = sorted(os.listdir(folder))  # sorted: same order on every OS
        for file in files:
            path = os.path.join(folder, file)
            desc = extract_local_features(path)
            if desc is None:
                continue
            train_descs = np.concatenate((train_descs, desc), axis=0)

    # Create vocabulary
    print('Creating vocabulary...')
    term_crit = (cv.TERM_CRITERIA_EPS, 30, 0.1)
    trainer = cv.BOWKMeansTrainer(k, term_crit, 1, cv.KMEANS_PP_CENTERS)
    vocabulary = trainer.cluster(train_descs.astype(np.float32))
    np.save('vocabulary.npy', vocabulary)
    return vocabulary


def load_vocabulary():
    # Load vocabulary
    vocabulary = np.load('vocabulary.npy')
    return vocabulary


def create_index(train_folders, vocabulary):
    print('Creating index...')
    img_paths = []
    bow_descs = np.zeros((0, vocabulary.shape[0]))
    for folder in train_folders:
        files = sorted(os.listdir(folder))  # sorted: same order on every OS
        for file in files:

            path = os.path.join(folder, file)
            img = cv.imread(path)
            if img is None:
                continue
            bow_desc = DescriptorExtractor(path, vocabulary)

            img_paths.append(path)
            bow_descs = np.concatenate((bow_descs, bow_desc), axis=0)

    np.save('index.npy', bow_descs)
    with open('index_paths.txt', mode='w+') as file:
        json.dump(img_paths, file)
    return img_paths, bow_descs


def load_index():
    # Load Index
    bow_descs = np.load('index.npy')
    with open('index_paths.txt', mode='r') as file:
        img_paths = json.load(file)
    return img_paths, bow_descs


def DescriptorExtractor(path, vocabulary):
    img = cv.imread(path)
    kp = sift.detect(img)
    desc = sift.compute(img, kp)
    desc = desc[1]
    bow_desc = np.zeros((1, vocabulary.shape[0]),"float32")
    for d in range(desc.shape[0]):
        distances = np.sum((desc[d, :] - vocabulary) ** 2,
                           axis=1)  # distance of the descriptor to every visual word
        mini = np.argmin(distances)  # closest visual word
        bow_desc[0, mini] += 1
    if np.sum(bow_desc) > 0:
        bow_desc = bow_desc / np.sum(bow_desc)  # normalise
    return bow_desc


def knn(path, descs, labels, vocabulary, k):
    desc = DescriptorExtractor(path, vocabulary)
    neighboors = []
    distances = []

    diff = descs - desc
    diff = np.square(diff)
    dist = np.sum(diff, axis=1)

    z = np.argpartition(dist,k)

    distances = dist[z[:k]]  # distances of the k nearest neighbours
    neighboors = labels[z[:k]]

    bin = np.bincount(neighboors)
    res = np.array(np.where(bin == np.amax(bin)))
    res = res[0]

    dis1 = 0
    dis2 = 0
    dis3 = 0
    dis4 = 0
    dis5 = 0

    for i in range(0,np.size(neighboors)):
        if neighboors[i] == 1:
            dis1 += distances[i]
        if neighboors[i] == 2:
            dis2 += distances[i]
        if neighboors[i] == 3:
            dis3 += distances[i]
        if neighboors[i] == 4:
            dis4 += distances[i]
        if neighboors[i] == 5:
            dis5 += distances[i]

    Sumdistances = [dis1, dis2, dis3, dis4, dis5]

    Edistance = []

    for i in range(0,np.size(res)):
        Edistance.append(Sumdistances[res[i]-1])

    a = np.argmin(Edistance)
    result = res[a]
    distances = np.array(distances,"float32")
    return result, neighboors, distances


def SVM_train(bow_descs,labels,name,kernel):
    svm = cv.ml.SVM_create()
    svm.setType(cv.ml.SVM_C_SVC)
    svm.setKernel(kernel)
    svm.setTermCriteria((cv.TERM_CRITERIA_COUNT, 100, 1.e-06))
    svm.trainAuto(bow_descs.astype(np.float32), cv.ml.ROW_SAMPLE, labels)
    svm.save(name)


def SVM_train_all(bow_descs, labels, kernel, folder="."):
    """One-versus-all: one binary SVM per class."""
    for i in range(len(CLASSES)):
        SVM_train(bow_descs, (labels == i + 1).astype(np.int32), os.path.join(folder, "svm%d" % (i + 1)), kernel)


def SVMpredict(path, vocabulary, folder="."):
    bow_desc = DescriptorExtractor(path, vocabulary)
    responses = []
    for i in range(len(CLASSES)):
        svm = cv.ml.SVM_load(os.path.join(folder, "svm%d" % (i + 1)))
        response = svm.predict(bow_desc.astype(np.float32), flags=cv.ml.STAT_MODEL_RAW_OUTPUT)
        responses.append(response[1])
    # with RAW_OUTPUT the decision value is smaller (more negative) for a more confident "yes"
    return int(np.argmin(np.array(responses))) + 1
