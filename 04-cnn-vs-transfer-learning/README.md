# 4. CNN vs transfer learning

Two Keras/TensorFlow models on the 5 Caltech-256 classes of project 3. See the
[main README](../README.md#4-cnn-vs-transfer-learning) for the results.

| Notebook | Model | Test accuracy |
|---|---|---|
| [own_cnn.ipynb](notebooks/own_cnn.ipynb) | CNN trained from scratch | 88.5% |
| [vgg16_transfer_learning.ipynb](notebooks/vgg16_transfer_learning.ipynb) | VGG16 (ImageNet) fine-tuned | 98.1% |

The submitted VGG16 notebook evaluated the test images with a different preprocessing than the training images
(`rescale=1./255` instead of `vgg16.preprocess_input`), which gave 71% test accuracy despite 99% on validation.
The notebook here fixes this and was rerun on Colab (T4 GPU): 98.1%.

## Run

Open the notebooks in Google Colab (GPU runtime) and upload the dataset zip to your Google Drive.

## Data

The same Caltech-256 subset as project 3, as a zip file `imagedb_caltech_2.zip` with the folders
`caltech/imagedb` and `caltech/imagedb_test`, read from `MyDrive/` in Colab. Not included.
