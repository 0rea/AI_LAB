import cv2
import math
from ultralytics import YOLO

# 1. โหลดโมเดลที่เราเทรนเอง (จับหน้า Bas)
print("Loading Face Model...")
model_face = YOLO('runs/detect/train/weights/best.pt')

# 2. โหลดโมเดลมาตรฐาน (จับมือถือ)
print("Loading Mobile Model...")
model_mobile = YOLO('yolo11n.pt')

cap = cv2.VideoCapture(0)
print("Camera started. Press 'q' to capture and quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # ==========================================
    # ส่วนที่ 1: ตรวจจับหน้าตัวเอง (Bas) และคัดกรองคนอื่น (Unknown)
    # ==========================================
    results_face = model_face(frame, stream=True, verbose=False)
    for r in results_face:
        for box in r.boxes:
            conf = math.ceil((box.conf[0] * 100)) / 100
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # เช็คความแม่นยำ: ถ้า >= 80% (0.80) คือ Bas, ต่ำกว่าคือ Unknown
            if conf >= 0.85:
                label = f"Nattapong {conf*100:.1f}%"
                color = (0, 255, 0) # กรอบสีเขียว
            else:
                label = f"Unknown {conf*100:.1f}%"
                color = (0, 0, 255) # กรอบสีแดง

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # ==========================================
    # ส่วนที่ 2: ตรวจจับโทรศัพท์มือถือ (Mobile)
    # ==========================================
    results_mobile = model_mobile(frame, stream=True, verbose=False)
    for r in results_mobile:
        for box in r.boxes:
            cls = int(box.cls[0])
            # Class 67 ใน YOLO11 คือ cell phone
            if cls == 67: 
                conf = math.ceil((box.conf[0] * 100)) / 100
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                label_mobile = f"Mobile {conf*100:.1f}%"
                color_mobile = (255, 0, 255) # กรอบสีฟ้าคราม
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_mobile, 2)
                cv2.putText(frame, label_mobile, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_mobile, 2)

    # ==========================================
    # แสดงผลและ Capture
    # ==========================================
    cv2.imshow('AI Exam - Face & Object Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        cv2.imwrite("capture_result.jpg", frame)
        print("✅ รูปถูกเซฟลงไฟล์ capture_result.jpg เรียบร้อยแล้ว!")
        break

cap.release()
cv2.destroyAllWindows()