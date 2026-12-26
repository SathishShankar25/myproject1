import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Libraries imported successfully!")

import os

DATASET_PATH = "/content/AI_Handwriting_Project/dataset/raw"

image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

image_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.lower().endswith(image_extensions):
            image_files.append(os.path.join(root, file))

print("Total Images:", len(image_files))

from google.colab import drive
drive.mount('/content/drive')

import os

DATASET_PATH = "/content/drive/MyDrive/AI_Handwriting_Project/dataset/raw"

image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

image_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.lower().endswith(image_extensions):
            image_files.append(os.path.join(root, file))

print("Path exists:", os.path.exists(DATASET_PATH))
print("Total Images:", len(image_files))

plt.figure(figsize=(12, 8))

for i in range(min(12, len(image_files))):
    img = Image.open(image_files[i])

    plt.subplot(3, 4, i + 1)
    plt.imshow(img, cmap='gray')
    plt.title(os.path.basename(image_files[i]))
    plt.axis('off')

plt.tight_layout()
plt.show()

dimensions = []

for file in tqdm(image_files):
    try:
        img = Image.open(file)
        dimensions.append(img.size)
    except Exception:
        pass

df = pd.DataFrame(dimensions, columns=['Width', 'Height'])

print(df.describe())

plt.figure(figsize=(8, 5))

plt.scatter(
    df['Width'],
    df['Height'],
    alpha=0.5
)

plt.xlabel("Image Width")
plt.ylabel("Image Height")
plt.title("Handwriting Image Dimensions")

plt.show()

cleaned_path = "/content/AI_Handwriting_Project/dataset/cleaned"

os.makedirs(cleaned_path, exist_ok=True)

valid_images = []
corrupted_images = []

for file in tqdm(image_files):

    try:
        img = cv2.imread(file)

        if img is None:
            corrupted_images.append(file)
            continue

        if img.size == 0:
            corrupted_images.append(file)
            continue

        valid_images.append(file)

    except Exception:
        corrupted_images.append(file)

print("Valid images:", len(valid_images))
print("Corrupted images:", len(corrupted_images))

img = cv2.imread(valid_images[0])

gray = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2GRAY
)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis("off")

plt.show()

denoised = cv2.medianBlur(gray, 3)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap='gray')
plt.title("Original Grayscale")

plt.subplot(1, 2, 2)
plt.imshow(denoised, cmap='gray')
plt.title("After Noise Removal")

plt.show()

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(denoised)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(denoised, cmap='gray')
plt.title("Before Contrast Enhancement")

plt.subplot(1, 2, 2)
plt.imshow(enhanced, cmap='gray')
plt.title("After Contrast Enhancement")

plt.show()

_, binary = cv2.threshold(
    enhanced,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

plt.figure(figsize=(6, 4))

plt.imshow(binary, cmap='gray')
plt.title("Binary Handwriting Image")
plt.axis("off")

plt.show()

def crop_handwriting(image):

    # Convert dark handwriting into foreground
    _, thresh = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    coords = cv2.findNonZero(thresh)

    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)

    cropped = image[y:y+h, x:x+w]

    return cropped

cropped = crop_handwriting(binary)

plt.imshow(cropped, cmap='gray')
plt.title("Cropped Handwriting")
plt.axis("off")
plt.show()

def resize_image(image, size=(64, 64)):

    target_width, target_height = size

    h, w = image.shape

    scale = min(
        target_width / w,
        target_height / h
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.full(
        (target_height, target_width),
        255,
        dtype=np.uint8
    )

    x_offset = (target_width - new_w) // 2
    y_offset = (target_height - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas

# Resize the cropped image first
resized = resize_image(cropped)

# Normalize the pixel values
normalized = resized.astype(
    np.float32
) / 255.0

print("Minimum:", normalized.min())
print("Maximum:", normalized.max())
print("Shape:", normalized.shape)

normalized = 1.0 - normalized

def preprocess_handwriting(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return None

    # 1. Grayscale
    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    # 2. Noise removal
    denoised = cv2.medianBlur(gray, 3)

    # 3. Contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # 4. Thresholding
    _, binary = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 5. Cropping
    cropped = crop_handwriting(binary)

    # 6. Resizing
    resized = resize_image(
        cropped,
        (64, 64)
    )

    # 7. Normalization
    normalized = resized.astype(
        np.float32
    ) / 255.0

    return normalized

processed = preprocess_handwriting(
    valid_images[0]
)

plt.imshow(processed, cmap='gray')
plt.title("Final Preprocessed Image")
plt.axis("off")
plt.show()

processed_path = "/content/AI_Handwriting_Project/dataset/processed"

os.makedirs(processed_path, exist_ok=True)

for i, file in enumerate(tqdm(valid_images)):

    processed = preprocess_handwriting(file)

    if processed is None:
        continue

    output_file = os.path.join(
        processed_path,
        f"image_{i}.png"
    )

    cv2.imwrite(
        output_file,
        (processed * 255).astype(np.uint8)
    )

print("Dataset preprocessing completed!")

print("Total images:", len(valid_images))
print("Processed images:", len(os.listdir(processed_path)))

plt.figure(figsize=(8, 5))

sns.histplot(
    df['Width'],
    bins=30,
    kde=True
)

plt.title("Distribution of Image Width")
plt.xlabel("Width")
plt.ylabel("Frequency")

plt.show()

# Expected Directory Structure:
# dataset/
#     A/
#     B/
#     C/
#     D/

import os
import matplotlib.pyplot as plt

DATASET_PATH = "/content/drive/MyDrive/AI_Handwriting_Project/dataset/raw"
image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

if not os.path.exists(DATASET_PATH):
    print(f"Error: The directory '{DATASET_PATH}' does not exist.")
    print("Please ensure your Google Drive is mounted successfully by re-running the drive.mount cell.")
else:
    # Find subdirectories representing classes
    classes = [
        d for d in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, d))
    ]

    if len(classes) > 0:
        counts = []
        for cls in classes:
            folder = os.path.join(DATASET_PATH, cls)
            count = sum(
                f.lower().endswith(image_extensions)
                for f in os.listdir(folder)
            )
            counts.append(count)

        plt.figure(figsize=(8, 8))
        plt.pie(
            counts,
            labels=classes,
            autopct='%1.1f%%'
        )
        plt.title("Handwriting Character Distribution")
        plt.show()
    else:
        print(f"Directory exists, but no subdirectories representing classes were found in: {DATASET_PATH}")
        # Let's count files directly in this flat folder
        total_images = sum(
            f.lower().endswith(image_extensions)
            for f in os.listdir(DATASET_PATH)
        )
        print(f"Total images directly in raw folder: {total_images}")

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure valid_images is defined in the current workspace
try:
    valid_images
except NameError:
    print("'valid_images' not found in workspace. Reconstructing from DATASET_PATH...")
    DATASET_PATH = "/content/drive/MyDrive/AI_Handwriting_Project/dataset/raw"
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    image_files = []
    for root, dirs, files in os.walk(DATASET_PATH):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_files.append(os.path.join(root, file))
    valid_images = [f for f in image_files if cv2.imread(f) is not None]

features = []

for file in valid_images:
    img = cv2.imread(
        file,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        continue

    features.append({
        "Width": img.shape[1],
        "Height": img.shape[0],
        "Mean": np.mean(img),
        "Std": np.std(img),
        "Aspect_Ratio": img.shape[1] / img.shape[0]
    })

feature_df = pd.DataFrame(features)

plt.figure(figsize=(8, 6))
sns.heatmap(
    feature_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Feature Correlation Heatmap")
plt.show()

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=feature_df[['Width', 'Height']]
)

plt.title("Image Dimension Distribution")
plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=feature_df,
    x='Width',
    y='Height'
)

plt.title("Width vs Height")
plt.show()

from sklearn.cluster import KMeans

X = feature_df[
    ['Mean', 'Std', 'Aspect_Ratio']
]

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

feature_df['Cluster'] = kmeans.fit_predict(X_scaled)

sns.scatterplot(
    data=feature_df,
    x='Mean',
    y='Std',
    hue='Cluster',
    palette='viridis'
)

plt.title("Handwriting Image Clustering")
plt.show()

import os

# Define the base directory for processed images
base_processed_path = "/content/AI_Handwriting_Project/dataset/processed"

# Create subfolders for structured classification (e.g., A, B, C...)
classes_to_create = ['A', 'B', 'C']

for char_class in classes_to_create:
    class_path = os.path.join(base_processed_path, char_class)
    os.makedirs(class_path, exist_ok=True)
    print(f"Directory created/verified: {class_path}")

X = []
y = []

DATASET_PATH = "/content/AI_Handwriting_Project/dataset/processed"

for label in os.listdir(DATASET_PATH):

    folder = os.path.join(
        DATASET_PATH,
        label
    )

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        img = cv2.imread(
            path,
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            continue

        img = cv2.resize(img, (64, 64))

        X.append(img)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("X Shape:", X.shape)
print("Y Shape:", y.shape)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import cv2

X_list = []
y_list = []

# Ensure valid_images is defined
try:
    valid_images
except NameError:
    DATASET_PATH = "/content/drive/MyDrive/AI_Handwriting_Project/dataset/raw"
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    image_files = []
    for root, dirs, files in os.walk(DATASET_PATH):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_files.append(os.path.join(root, file))
    valid_images = [f for f in image_files if cv2.imread(f) is not None]

# Populate X and y directly from valid_images and our clustered targets
for i, file_path in enumerate(valid_images):
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        # Resize to standard size
        img_resized = cv2.resize(img, (64, 64))
        X_list.append(img_resized)

        # Use cluster label as a proxy target label if available, otherwise default to 0
        if 'feature_df' in globals() and 'Cluster' in feature_df.columns:
            y_list.append(str(feature_df.loc[i, 'Cluster']))
        else:
            y_list.append(str(i % 3)) # fallback 3-class distribution

X = np.array(X_list)
y = np.array(y_list)

# Normalize and reshape the input data
X = X.astype('float32') / 255.0
X = X.reshape(-1, 64, 64, 1)

# Encode categorical labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split into training and validation sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("Training Set Shape:", X_train.shape)
print("Testing Set Shape:", X_test.shape)

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X_train_svm = X_train.reshape(
    len(X_train), -1
)

X_test_svm = X_test.reshape(
    len(X_test), -1
)

svm_model = SVC(
    kernel='rbf',
    C=5
)

svm_model.fit(
    X_train_svm,
    y_train
)

svm_predictions = svm_model.predict(
    X_test_svm
)

svm_accuracy = accuracy_score(
    y_test,
    svm_predictions
)

print("SVM Accuracy:", svm_accuracy)

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train_svm,
    y_train
)

rf_predictions = rf_model.predict(
    X_test_svm
)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("Random Forest Accuracy:", rf_accuracy)

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

num_classes = len(encoder.classes_)

cnn_model = Sequential([

    Conv2D(
        32,
        (3, 3),
        activation='relu',
        input_shape=(64, 64, 1)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation='relu'),

    Dropout(0.3),

    Dense(
        num_classes,
        activation='softmax'
    )
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = cnn_model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.2
)

cnn_loss, cnn_accuracy = cnn_model.evaluate(
    X_test,
    y_test
)

print("CNN Accuracy:", cnn_accuracy)

cnn_model.save(
    "/content/cnn_model.keras"
)

results = pd.DataFrame({

    'Algorithm': [
        'SVM',
        'Random Forest',
        'CNN'
    ],

    'Accuracy': [
        svm_accuracy,
        rf_accuracy,
        cnn_accuracy
    ]
})

print(results)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=results,
    x='Algorithm',
    y='Accuracy'
)

plt.title("Algorithm Performance Comparison")
plt.ylim(0, 1)

plt.show()

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Compute confusion matrix
cm = confusion_matrix(
    y_test,
    cnn_model.predict(X_test).argmax(axis=1)
)

# Plot heatmap of confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

def generate_recommendations(
    accuracy,
    spacing_score,
    alignment_score
):

    recommendations = []

    if accuracy < 70:
        recommendations.append(
            "Practice letter formation and character recognition."
        )

    if spacing_score < 70:
        recommendations.append(
            "Practice maintaining equal spacing between letters and words."
        )

    if alignment_score < 70:
        recommendations.append(
            "Practice writing along ruled lines."
        )

    if len(recommendations) == 0:
        recommendations.append(
            "Excellent progress! Continue regular handwriting practice."
        )

    return recommendations

import sys
import subprocess

# Dynamically ensure streamlit is installed in the active kernel
try:
    import streamlit as st
except ImportError:
    print("Installing missing library 'streamlit'...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
    import streamlit as st

import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="AI Handwriting Recognition",
    page_icon="✍️",
    layout="wide"
)

st.title("AI Handwriting Recognition & Personalized Learning")

st.write(
    "Upload handwriting images to recognize characters "
    "and receive learning recommendations."
)

# Load trained model
try:
    model = load_model("cnn_model.keras")
except Exception as e:
    st.error(f"Could not load 'cnn_model.keras'. Please verify the model file exists in the directory. Error: {e}")

uploaded_file = st.file_uploader(
    "Upload handwriting image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded handwriting",
        width=300
    )

    img = np.array(image)
    img = cv2.resize(img, (64, 64))
    img = img.astype("float32") / 255.0
    img = img.reshape(1, 64, 64, 1)

    if 'model' in locals():
        prediction = model.predict(img)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.subheader("Recognition Result")
        st.success(f"Predicted character index: {predicted_class}")
        st.write(f"Model confidence: {confidence:.2f}%")

    st.info(
        "For improved handwriting, practice regularly "
        "and maintain consistent letter spacing."
    )

