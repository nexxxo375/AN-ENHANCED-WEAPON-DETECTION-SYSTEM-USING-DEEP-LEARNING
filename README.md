# Enhanced Weapon Detection System Using Deep Learning

Complete Flask, TensorFlow and MySQL 8 academic project for Python 3.10.11. It is based on the attached 2026 paper's image-based weapon-detection workflow while providing a practical student implementation with four compact CNN classifiers.

## Main features

- Admin login: `admin / admin`
- User registration with 11 fields and hashed passwords
- PyMySQL-only database connection
- Labelled image dataset upload as ZIP
- Built-in 540-image demonstration dataset
- Image count and class-wise count after loading
- Ten selectable image preprocessing/augmentation feature groups
- 80% training and 20% testing split with exact counts
- Simple CNN, Deep CNN, Separable CNN and Residual CNN
- Accuracy, weighted precision, recall and F1-score
- Confusion matrix and training/validation graph for every CNN
- Algorithm comparison chart and automatic best-model selection
- User image prediction with confidence and safety message
- CCTV surveillance video clip weapon detection (.mp4, .avi, .mov, .mkv, .webm) with real-time HUD annotations
- In-browser playback of processed surveillance video with threat border and classification banner
- Peak threat snapshot evidence and timestamped detection timeline
- Uploaded prediction image and video results remain visible with the result
- User prediction history and admin-wide history stored in MySQL (supporting both image and video records)
- Old generated models, graphs and confusion matrices are deleted before each new training run
- Responsive `base.html` design with Venkat Innovative Projects website and YouTube links

## Recommended real dataset

For the best academic result, use a balanced subset of **Google Open Images V7** with weapon-related annotated images and a carefully collected `No_Weapon` negative class. Open Images provides millions of images and extensive bounding-box/image-level annotations: https://storage.googleapis.com/openimages/web/index.html

For this classification application, crop annotated weapon boxes into class folders:

```text
weapon_dataset/
  Pistol/
    image001.jpg
    image002.jpg
  Knife/
    image001.jpg
  No_Weapon/
    image001.jpg
```

Compress `weapon_dataset` as ZIP and upload it. Use at least 500 clear images per class for a meaningful experiment. Balance the classes and include different lighting, angles, scales, CCTV quality, occlusion and realistic benign objects. The included generated sample is only for immediate execution and UI demonstration; do not report its accuracy as a real-world research result.

## Installation on Windows

Open Command Prompt inside the extracted project folder:

```bat
py -3.10 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow installation is large and may take several minutes. This project pins TensorFlow 2.15.1 and NumPy 1.26.4 to avoid the common NumPy 2.x compatibility problem.

## MySQL setup

Run `database.sql` in MySQL Workbench, or use:

```bat
mysql -u root -p < database.sql
```

The defaults in `config.py` are:

```text
Host: localhost
Port: 3306
User: root
Password: root
Database: weapon_detection_db
```

If your password is different:

```bat
set MYSQL_PASSWORD=your_mysql_password
```

## Run the application

```bat
python app.py
```

Open http://127.0.0.1:5000

## Correct demonstration order

1. Run `python generate_sample_dataset.py` only if the `dataset/weapon_sample` folder is missing.
2. Open Admin Login and enter `admin / admin`.
3. Open Dataset & Training.
4. Click **Use Built-in Sample** or upload a labelled ZIP.
5. Review total images and class-wise counts.
6. Keep all ten feature groups selected and use 6 epochs for a fast demonstration.
7. Click **Preprocess & Train Four CNNs**.
8. Review original/processed counts, 80/20 split, metrics, comparison graph, histories and confusion matrices.
9. Register and login as a user.
10. Upload an image on Detect Weapon and review the class, confidence and safety message.
11. Open My Predictions to verify that the result and image were stored.

## Automatic result cleanup

Before every new training run, `clean_results()` deletes old `.keras` models and generated files inside `static/results`. It then produces only the current run's graphs. User images, uploaded datasets, source code and MySQL records are not deleted. Flask uses `use_reloader=False`, preventing deep-learning training from accidentally starting twice in debug mode.

## Paper alignment and honest scope

The paper combines SSD and Faster R-CNN for weapon localization in CCTV images and reports 73.58% accuracy. This package uses image classification with four lightweight CNN architectures so that students can train and compare models on a normal laptop. It detects the dominant class in a complete uploaded image; it does not draw bounding boxes or claim to reproduce the paper's exact result. A future production version can replace the classifier with YOLO or TensorFlow Object Detection API models trained on bounding-box annotations.

## Important safety note

This is an academic prototype, not a certified public-safety system. A prediction should be reviewed by trained personnel. Do not use automated output alone to confront, accuse or take action against a person.

