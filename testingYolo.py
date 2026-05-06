from ultralytics import YOLO

print("Loading model...")

model = YOLO("yolov8m.pt")
print("Model loaded. Running inference...")

results = model.train(data="fruits-1/data.yaml", epochs=1, imgsz=640, batch=16)

print(f"Training completed.")

trained_model = YOLO("runs/detect/train/weights/best.pt")
results = model.train(data="fruits-1/data.yaml", epochs=1, imgsz=640, batch=16, resume = True)
trained_model = YOLO("runs/detect/train/weights/best.pt")
trained_model.export(format="onnx", dynamic=True, simplify=True)
results = trained_model("fruits-1/test/images/Image_1_jpg.rf.0834652a53a2c0afd59eec20bde6660a.jpg")
print("Inference completed. Results:")
for result in results:
    # Extract boxes with class info
    if result.boxes is not None:
        for box in result.boxes:
            conf = box.conf.item()  # Confidence score
            cls = int(box.cls.item())  # Class index
            class_name = result.names[cls]  # Class name
            coords = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            print(f"Detected: {class_name} | Confidence: {conf:.2f} | Box: {coords}")
    else:
        print("No detections found")