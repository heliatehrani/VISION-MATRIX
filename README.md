# VISION MATRIX
### Image Classification with CNN and Object Detection with YOLO

# Project Overview

VISION MATRIX is a computer vision project that combines **Convolutional Neural Networks (CNN)** and **YOLO (You Only Look Once)** to perform image classification and object detection.

The project aims to explore deep learning techniques for image understanding and visual recognition.

# Features

- **Image Classification:** Classifies images using a custom-trained CNN model.
- **Object Detection:** Detects and localizes objects in images using YOLO.
- **Model Training:** Includes the CNN training notebook.
- **Visualization:** Provides training accuracy and validation performance plots.
- **Interactive Interface:** Uses Streamlit to provide a user-friendly application.

# Technologies Used

- Python
- TensorFlow / Keras
- YOLO
- Ultralytics
- Streamlit
- NumPy
- OpenCV
- Matplotlib
- Jupyter Notebook / Google Colab

# Project Structure

```text
VISION-MATRIX/
│
├── images/
│   ├── accurancy (1).png
│   ├── historyplt (1).png
│   └── val_accurancy (1).png
│
├── model/
│   └── CNNsession16.keras
│
├── CNN_Training.ipynb
├── streamlit2_app.py
├── yolov8n.pt
├── yolo11m.pt
├── requirements.txt
└── README.md
```

# Installation

1. Clone the repository:

```bash
git clone https://github.com/heliatehrani/VISION-MATRIX.git
```

2. Navigate to the project directory:

```bash
cd VISION-MATRIX
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

#  Run the Application

Start the Streamlit application:

```bash
streamlit run streamlit2_app.py
```

#  Model Training

The CNN model was developed and trained using a Jupyter Notebook / Google Colab environment.

The training notebook and saved model are included in this repository.

# Results

Training and validation performance visualizations are available in the `images/` directory.

# Author

**Helia Haji Zeinolabedin Tehrani**

# License

This project is developed for educational and academic purposes.


# Academic Information

- **Student:** Helia Haji Zeinolabedin Tehrani
- **Instructor:**     Vahid Ghorbani
- **Training Institute:** Sematec
- **Project Title:** VISION MATRIX
- **Project Type:** Computer Vision & Deep Learning
