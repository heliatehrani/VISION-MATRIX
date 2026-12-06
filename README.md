
# Vision Matrix

**Image classification with a custom CNN, compared against YOLO object detection.**

Vision Matrix is a computer vision project built with TensorFlow/Keras and Streamlit. A convolutional neural network trained from scratch classifies images into 11 classes, and an interactive app lets you test its robustness and compare it with a pretrained YOLO detector.

## Features

- **Image classification:** the CNN predicts one of 11 classes and shows the probability of every class.
- **Stress test ("Fool the AI"):** add noise, blur, rotation, brightness and contrast changes and watch the confidence change as noise grows.
- **CNN vs YOLO:** run the same image through both. YOLO detects and localizes objects from its 80 pretrained COCO categories; the CNN classifies the whole image into the 11 project classes.
- **Training notebook:** `CNN_Training.ipynb` contains the complete data preparation and training process, with accuracy plots.

## Dataset

11,957 images in 11 classes (the dataset is not included in this repository).

| Class | Images | Class | Images |
|---|---|---|---|
| Peugeot 206 | 1,417 | horse | 511 |
| bird | 1,510 | laptop | 1,407 |
| carpet | 1,469 | perfume | 1,008 |
| cat | 788 | sheep | 581 |
| cellphone | 1,233 | fish | 630 |
| dog | 1,403 | | |

- Stratified split: 70% train (8,369), 15% validation (1,794), 15% test (1,794), `random_state=42`.
- Images resized to 200 x 200, loaded with OpenCV (BGR channel order) and scaled to the 0-1 range.
- Data augmentation on the training set only (random rotation of ±20°, horizontal flip, brightness 0.8-1.2). Each training image gets one augmented copy, giving 16,738 training images.

## Model

| | |
|---|---|
| Input | 200 x 200 x 3 |
| Architecture | 5 convolutional layers (32, 64, 64, 128, 128 filters, 3x3) with max pooling, dropout (0.2) and batch normalization, then Flatten, Dense(32) and a softmax output over 11 classes |
| Training | Adam, categorical cross-entropy, batch size 64, 60 epochs |
| **Test accuracy** | **71.9%** (final model, 1,794 test images) |
| Framework | TensorFlow / Keras |

Training curves are in the `images/` folder:

![Training accuracy](images/accurancy%20%281%29.png)
![Validation accuracy](images/val_accurancy%20%281%29.png)
![Training history](images/historyplt%20%281%29.png)

## Limitations

- **Overfitting:** at epoch 60 the training accuracy is about 96.5%, while the test accuracy is 71.9%. The model memorizes the training images better than it generalizes.
- **Evaluation:** the test split was also used as the validation set while training, so there is no separate unseen set and the reported accuracy may be slightly optimistic.
- **Class imbalance:** classes range from 511 (horse) to 1,510 (bird) images.
- **Dataset bias:** many fish images are aquarium photos, so densely patterned images (for example some carpets) can be classified as fish with high confidence. High confidence does not guarantee a correct prediction.
- The CNN classifies a whole image into one class; it cannot locate objects or handle several objects in one image. This is why YOLO is included in the comparison tab.
- Noise, blur and unusual lighting reduce accuracy, as the stress test shows.

**Possible improvements:** early stopping and checkpointing on a separate validation set, stronger augmentation, more varied data, transfer learning (e.g. MobileNetV2) and class weights.

## Technologies

Python, TensorFlow / Keras, Ultralytics YOLO, Streamlit, Plotly, OpenCV, NumPy, Pillow, scikit-learn, Matplotlib, Jupyter Notebook / Google Colab.

## Project structure

```text
VISION-MATRIX/
├── images/
│   ├── accurancy (1).png
│   ├── historyplt (1).png
│   └── val_accurancy (1).png
├── model/
│   └── CNNsession16.keras
├── CNN_Training.ipynb
├── streamlit2_app.py
├── yolov8n.pt
├── yolo11m.pt
├── requirements.txt
├── LICENSE
└── README.md
```

## Run locally

```bash
git clone https://github.com/heliatehrani/VISION-MATRIX.git
cd VISION-MATRIX
pip install -r requirements.txt
streamlit run streamlit2_app.py
```

The app uses `yolo11m.pt` from the repository (Ultralytics downloads it automatically if it is missing).

## Author

**Helia Haji Zeinolabedin Tehrani**
[LinkedIn](https://www.linkedin.com/in/helia-tehrani-3654b531b) · [GitHub](https://github.com/heliatehrani)

## Academic information

- **Project:** Vision Matrix, Computer Vision and Deep Learning
- **Instructor:** Vahid Ghorbani ([LinkedIn](https://www.linkedin.com/in/vahidghorbani/))
- **Training institute:** [Sematec](https://www.linkedin.com/company/sematec/)

## License

Released under the [MIT License](LICENSE).
