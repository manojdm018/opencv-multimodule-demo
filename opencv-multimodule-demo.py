"""
OpenCV Multi-Module Demo Application
=====================================

Demonstrates: core, imgcodecs, highgui, imgproc, videoio, features2d,
objdetect, and dnn modules in a single modular script.

Works in:
  - Local environment (Windows/Linux/Mac) with a display -> uses cv2.imshow
  - Google Colab (no display) -> automatically falls back to cv2_imshow
    and skips the live webcam window (Colab has no native cv2 webcam access).

Required external files (NOT included, download separately):
  1. Haar Cascade (face detection):
     File: haarcascade_frontalface_default.xml
     - Usually shipped with opencv-python. Auto-located via cv2.data.haarcascades.
     - Manual download: https://github.com/opencv/opencv/raw/master/data/haarcascades/haarcascade_frontalface_default.xml

  2. MobileNet-SSD (DNN object detection), Caffe model:
     File 1: MobileNetSSD_deploy.prototxt
     File 2: MobileNetSSD_deploy.caffemodel
     Download (well-known community mirror):
       https://github.com/chuanqi305/MobileNet-SSD
       (prototxt is in the repo; caffemodel is linked from the repo's README /
        releases, e.g. https://drive.google.com/file/d/0B3gersZ2cHIxRm5PMWRoTkdHdHc)
     Place both files in the same folder as this script, or update
     PROTOTXT_PATH / MODEL_PATH below.

Author: Demo for educational purposes.
"""

import os
import sys
import cv2
import numpy as np

# --------------------------------------------------------------------------
# Environment detection: Colab vs local (controls how we "display" images)
# --------------------------------------------------------------------------
try:
    from google.colab.patches import cv2_imshow  # type: ignore
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# --------------------------------------------------------------------------
# Configuration / file paths (edit these if your files live elsewhere)
# --------------------------------------------------------------------------
OUTPUT_DIR = "outputs"
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
PROTOTXT_PATH = "MobileNetSSD_deploy.prototxt"
MODEL_PATH = "MobileNetSSD_deploy.caffemodel"
DNN_CONFIDENCE_THRESHOLD = 0.4

# PASCAL VOC class labels used by the standard MobileNet-SSD Caffe model
DNN_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor",
]


# ==========================================================================
# Utility functions
# ==========================================================================

def ensure_output_dir():
    """Create the output directory for saved images if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def show_image(window_name, image):
    """
    Display an image using the right backend for the current environment.
    - Colab: uses cv2_imshow (renders inline in the notebook).
    - Local: uses cv2.imshow + waitKey so a real highgui window appears.
    """
    if image is None:
        print(f"[WARN] Cannot display '{window_name}': image is None.")
        return

    if IN_COLAB:
        print(f"--- {window_name} ---")
        cv2_imshow(image)
    else:
        cv2.imshow(window_name, image)
        cv2.waitKey(0)  # wait for a key press before moving to the next step


def save_image(filename, image):
    """Save an image to disk using imgcodecs (cv2.imwrite)."""
    if image is None:
        print(f"[WARN] Skipping save for '{filename}': image is None.")
        return
    ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, filename)
    success = cv2.imwrite(path, image)
    if success:
        print(f"[SAVED] {path}")
    else:
        print(f"[ERROR] Failed to save {path}")


# ==========================================================================
# 1. Image Input
# ==========================================================================

def load_image_from_user():
    """
    Prompt the user for an image path and load it with imgcodecs (cv2.imread).
    Retries on invalid path / load failure, with an option to quit.
    """
    while True:
        path = input("Enter the path to an image file (or 'q' to quit): ").strip()
        if path.lower() == "q":
            sys.exit("Exiting at user's request.")

        if not os.path.isfile(path):
            print(f"[ERROR] File not found: '{path}'. Please try again.\n")
            continue

        image = cv2.imread(path)  # imgcodecs module
        if image is None:
            print(f"[ERROR] OpenCV could not decode '{path}'. "
                  "Is it a valid image file? Please try again.\n")
            continue

        print(f"[OK] Loaded image: {path}")
        return image


# ==========================================================================
# 2. Display original (highgui)
# ==========================================================================

def display_original(image):
    show_image("Original Image", image)


# ==========================================================================
# 3. Image Properties (core)
# ==========================================================================

def print_image_properties(image):
    """Print shape, size, and dtype using core module attributes."""
    print("\n--- Image Properties (core) ---")
    print(f"Shape (H, W, Channels): {image.shape}")
    print(f"Size (total elements):  {image.size}")
    print(f"Data type:              {image.dtype}")
    print("--------------------------------\n")


# ==========================================================================
# 4. Image Processing (imgproc)
# ==========================================================================

def process_image_imgproc(image):
    """
    Convert to grayscale, apply Gaussian Blur, and run Canny edge detection.
    Returns (gray, blurred, edges).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

    show_image("Grayscale", gray)
    show_image("Gaussian Blur", blurred)
    show_image("Canny Edges", edges)

    return gray, blurred, edges


# ==========================================================================
# 5. Feature Detection (features2d) - ORB
# ==========================================================================

def detect_orb_features(image):
    """Detect ORB keypoints/descriptors and draw them on a copy of the image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=500)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    keypoints_image = cv2.drawKeypoints(
        image, keypoints, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    print(f"[ORB] Detected {len(keypoints)} keypoints.")
    if descriptors is not None:
        print(f"[ORB] Descriptor matrix shape: {descriptors.shape}")

    show_image("ORB Keypoints", keypoints_image)
    return keypoints_image, keypoints, descriptors


# ==========================================================================
# 6. Face Detection (objdetect) - Haar Cascade
# ==========================================================================

def detect_faces_haar(image):
    """Detect faces with a Haar cascade classifier and draw bounding boxes."""
    if not os.path.isfile(HAAR_CASCADE_PATH):
        print(f"[ERROR] Haar cascade file not found at: {HAAR_CASCADE_PATH}")
        print("        Download it from: https://github.com/opencv/opencv/raw/"
              "master/data/haarcascades/haarcascade_frontalface_default.xml")
        return image.copy(), []

    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if face_cascade.empty():
        print("[ERROR] Failed to load Haar cascade classifier (corrupt file?).")
        return image.copy(), []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    result = image.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 0), 2)

    print(f"[Haar] Detected {len(faces)} face(s).")
    show_image("Face Detection (Haar Cascade)", result)
    return result, faces


# ==========================================================================
# 7. Object Detection (dnn) - MobileNet SSD
# ==========================================================================

def detect_objects_dnn(image):
    """
    Run a pre-trained MobileNet-SSD Caffe model to detect objects,
    drawing bounding boxes with class labels and confidence scores.
    """
    if not (os.path.isfile(PROTOTXT_PATH) and os.path.isfile(MODEL_PATH)):
        print("[ERROR] DNN model files missing. Expected:")
        print(f"        Prototxt:   {PROTOTXT_PATH}")
        print(f"        Caffemodel: {MODEL_PATH}")
        print("        Get them from: https://github.com/chuanqi305/MobileNet-SSD")
        return image.copy()

    try:
        net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
    except cv2.error as e:
        print(f"[ERROR] Failed to load DNN model: {e}")
        return image.copy()

    result = image.copy()
    (h, w) = image.shape[:2]

    # MobileNet-SSD expects 300x300 input, mean-subtracted, scaled
    blob = cv2.dnn.blobFromImage(
        image, scalefactor=0.007843, size=(300, 300),
        mean=(127.5, 127.5, 127.5), swapRB=False, crop=False
    )
    net.setInput(blob)
    detections = net.forward()

    detected_count = 0
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < DNN_CONFIDENCE_THRESHOLD:
            continue

        class_id = int(detections[0, 0, i, 1])
        label_name = (DNN_CLASSES[class_id]
                      if 0 <= class_id < len(DNN_CLASSES) else "unknown")

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")

        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{label_name}: {confidence * 100:.1f}%"
        y_text = max(y1 - 10, 15)
        cv2.putText(result, label, (x1, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        detected_count += 1

    print(f"[DNN] Detected {detected_count} object(s) above "
          f"{DNN_CONFIDENCE_THRESHOLD:.0%} confidence.")
    show_image("Object Detection (MobileNet-SSD)", result)
    return result


# ==========================================================================
# 8. Webcam Capture (videoio)
# ==========================================================================

def webcam_capture_demo():
    """
    Open the default webcam and show a live feed until 'q' is pressed.
    Skipped automatically in Colab, since cv2.VideoCapture cannot access
    a local camera from a Colab runtime.
    """
    if IN_COLAB:
        print("[INFO] Skipping live webcam demo: not supported in Colab "
              "(no direct camera access via cv2.VideoCapture). "
              "Run this script locally to test the webcam feature.")
        return

    print("\n--- Webcam Capture (videoio) ---")
    print("Press 'q' in the video window to quit.\n")

    cap = cv2.VideoCapture(0)  # 0 = default system webcam
    if not cap.isOpened():
        print("[ERROR] Could not access the webcam. "
              "Check that it's connected and not in use by another app.")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from webcam.")
                break

            cv2.imshow("Webcam Live Feed - press 'q' to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] 'q' pressed. Closing webcam feed.")
                break
    finally:
        # Always release the camera, even if an error occurs
        cap.release()
        cv2.destroyWindow("Webcam Live Feed - press 'q' to quit")


# ==========================================================================
# Main application flow
# ==========================================================================

def main():
    print("=" * 60)
    print(" OpenCV Multi-Module Demo")
    print(" Modules: core | imgcodecs | highgui | imgproc | videoio")
    print("          features2d | objdetect | dnn")
    print("=" * 60)

    # --- 1 & 2: Load and display the original image ---
    image = load_image_from_user()
    display_original(image)

    # --- 3: Print core properties ---
    print_image_properties(image)

    # --- 4: imgproc transformations ---
    try:
        gray, blurred, edges = process_image_imgproc(image)
        save_image("grayscale.jpg", gray)
        save_image("edges.jpg", edges)
    except Exception as e:
        print(f"[ERROR] imgproc step failed: {e}")

    # --- 5: features2d (ORB) ---
    try:
        orb_image, kps, descs = detect_orb_features(image)
        save_image("orb_keypoints.jpg", orb_image)
    except Exception as e:
        print(f"[ERROR] features2d step failed: {e}")

    # --- 6: objdetect (Haar face detection) ---
    try:
        face_image, faces = detect_faces_haar(image)
        save_image("face_detection.jpg", face_image)
    except Exception as e:
        print(f"[ERROR] objdetect step failed: {e}")

    # --- 7: dnn (MobileNet-SSD object detection) ---
    try:
        dnn_image = detect_objects_dnn(image)
        save_image("object_detection.jpg", dnn_image)
    except Exception as e:
        print(f"[ERROR] dnn step failed: {e}")

    # --- 8: videoio (webcam live feed) ---
    try:
        webcam_capture_demo()
    except Exception as e:
        print(f"[ERROR] videoio step failed: {e}")

    # --- 10: Cleanup ---
    cv2.destroyAllWindows()
    print("\n[DONE] All windows closed. Outputs saved in:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()