from ultralytics import YOLO

# โหลดโมเดล YOLO11 ตัวเริ่มต้น
model = YOLO('yolo11n.pt')

if __name__ == '__main__':
    # สั่งเทรนโดยชี้ไปที่ไฟล์ data.yaml ของเรา
    print("เริ่มเทรนโมเดล...")
    results = model.train(data='data.yaml', epochs=50, imgsz=640)
    print("เทรนเสร็จสมบูรณ์!")