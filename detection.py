from ultralytics import YOLO

# 物体検出
model = YOLO("yolo11n-seg.pt")
results = model("kimoi.heic", show=True, save=True)