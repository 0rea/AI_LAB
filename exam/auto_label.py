from ultralytics import YOLO
import os

# โหลดโมเดล
model = YOLO("yolov8n.pt")

# โฟลเดอร์รูป
image_folder = "dataset/images"

# โฟลเดอร์ label
label_folder = "dataset/labels"
os.makedirs(label_folder, exist_ok=True)

# วนลูปทำ auto label
for img in os.listdir(image_folder):

    if img.endswith(".jpg") or img.endswith(".png"):

        path = os.path.join(image_folder, img)

        results = model(path)

        for r in results:
            boxes = r.boxes

            txt_name = img.replace(".jpg",".txt").replace(".png",".txt")
            txt_path = os.path.join(label_folder, txt_name)

            with open(txt_path,"w") as f:
                for box in boxes:
                    cls = int(box.cls[0])
                    x,y,w,h = box.xywhn[0]

                    f.write(f"{cls} {x} {y} {w} {h}\n")

print("Auto Label Complete")