# Pathological Gait Classification

A professional web application that utilizes a **Spatio-Temporal Graph Convolutional Network (ST-GCN)** to classify pathological gaits from 3D human skeleton data (Kinect v2 format).

## ✨ Features
- **Accurate AI Classification:** Deep learning model trained to classify six variations of gait:
  - Normal
  - Antalgic
  - Lurching
  - Stiff-Legged
  - Steppage
  - Trendelenburg
- **Biomechanical Analysis:** Calculates critical gait metrics including knee/hip Range of Motion (ROM), joint symmetry, stride height, and pelvic stability.
- **Visual 3D Animation:** Renders uploaded skeleton data sequentially in the browser.
- **Clinical Reporting:** Generates a printable clinical report detailing the detected gait abnormality, confidence score, and tailored physical rehabilitation exercises.

## 📋 Prerequisites
Make sure you have [Python 3.8+](https://www.python.org/downloads/) installed on your system.

## 🚀 How to Run the Application

Follow these instructions to run the web application locally on your machine.

### 1. Create a Virtual Environment (Recommended)
It is highly recommended to run this project inside a virtual environment to prevent dependency conflicts.

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
Once your virtual environment is active, install the required libraries:

```bash
pip install -r requirements.txt
```

### 3. Provide the Model Weights
Ensure that the trained model weight file (`stgcn_gait_final.pth` or `stgcn_gait_classifier.pth`) is placed in the root directory or inside the `models/` directory.

### 4. Start the Server
Run the Flask application:

```bash
python app.py
```

### 5. Access the Web Interface
Once the server starts running, open your web browser and navigate to:
**http://127.0.0.1:5000**

## 📂 Usage Instructions
1. Navigate to the web address provided above.
2. Click on the upload area to select a **CSV file** containing Kinect v2 skeleton tracking data. If you wish to test the system without real data, use one of the samples located inside the `test app/` folder.
3. Click "Analyze Gait".
4. Review the diagnostic classification, biomechanical breakdown, and recommended physical therapy exercises.
5. (Optional) Click "Generate Clinical Report" to print or save the findings as a PDF.
