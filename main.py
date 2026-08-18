from ultralytics import YOLO
YOLO("yolov8n.pt")

from transformers import OwlViTProcessor, OwlViTForObjectDetection
OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")