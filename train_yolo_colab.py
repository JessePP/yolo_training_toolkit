# Mount Google Drive to access dataset and save results
from google.colab import drive
drive.mount('/content/drive')


# Unzip the dataset from Google Drive into the Colab working directory
!unzip /content/drive/MyDrive/yolo_scrap/dataset.zip -d /content/


# Define YAML configuration for the YOLO dataset
# - train/val: paths to image directories
# - nc: number of classes
# - names: class labels
yaml_content = """train: /content/dataset/images/train
val: /content/dataset/images/val

nc: 3
names: ["scrap 1", "scrap 2", "scrap 3"]
"""

# Write the YAML config file to Google Drive
with open("/content/drive/MyDrive/yolo_scrap/data.yaml", "w") as f:
    f.write(yaml_content)

print("data.yaml repaired!")

# Load the YOLO model with pretrained weights
from ultralytics import YOLO

model = YOLO("yolo11m.pt")

# Start training
model.train(
    data="/content/drive/MyDrive/yolo_scrap/data.yaml",
    epochs=100,       # Total number of training epochs
    imgsz=640,        # Input image size
    batch=16,         # Batch size
    device=0,         # Use GPU (device index 0)
    project="/content/drive/MyDrive/yolo_scrap/runs",  # Output directory
    name="scrap_v1",  # Run name
    exist_ok=True,    # Overwrite existing run if it exists
    patience=20,      # Early stopping patience (epochs without improvement)
    plots=True,       # Save training plots
)


# Download the best trained model weights to local machine
from google.colab import files
files.download("/content/drive/MyDrive/yolo_scrap/runs/scrap_v1/weights/best.pt")
