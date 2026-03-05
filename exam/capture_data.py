import cv2
import os
import time

# สร้างโฟลเดอร์ย่อยสำหรับเก็บรูปภาพจะได้ไม่รก
save_dir = "dataset_images"
if not os.path.exists(save_dir):
        os.makedirs(save_dir)

# เปิดกล้อง Mac (ปกติจะเป็น 0 หรือ 1)
cap = cv2.VideoCapture(0)

total_photos = 50
capture_interval = 2.0  # ดีเลย์ 2 วินาทีต่อรูป
count = 0

print(f"เตรียมตัวถ่ายภาพ {total_photos} รูป... (ถ่ายทุกๆ {capture_interval} วินาที)")
time.sleep(3) # ให้เวลาเตรียมตัว 3 วินาทีก่อนเริ่มถ่ายรูปแรก

last_capture_time = time.time()

while count < total_photos:
    ret, frame = cap.read()
    if not ret:
        print("ไม่สามารถเปิดกล้องได้ ตรวจสอบ Permission ของ Mac ด้วยครับ")
        break
        
    # คำนวณเวลาที่ผ่านไป
    current_time = time.time()
    time_elapsed = current_time - last_capture_time
    
    # แสดงตัวหนังสือบนจอ (ใช้ copy เพื่อไม่ให้ตัวหนังสือติดไปในรูปที่เซฟ)
    display_frame = frame.copy()
    countdown = max(0, int(capture_interval - time_elapsed) + 1)
    
    cv2.putText(display_frame, f"Photo: {count}/{total_photos}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display_frame, f"Next in: {countdown}s", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Capture Dataset for YOLO", display_frame)

    # เมื่อครบเวลา 2 วินาที ให้เซฟรูป
    if time_elapsed >= capture_interval:
        filename = os.path.join(save_dir, f"bas_mobile_{count+1:02d}.jpg")
        cv2.imwrite(filename, frame) # บันทึกภาพต้นฉบับที่ไม่มีตัวหนังสือบัง
        print(f"บันทึกภาพที่ {count+1}: {filename}")
        count += 1
        last_capture_time = current_time

    # หากต้องการหยุดก่อน ให้กดปุ่ม 'q' บนคีย์บอร์ด
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("หยุดการถ่ายภาพชั่วคราว")
        break

cap.release()
cv2.destroyAllWindows()
print(f"เสร็จสิ้น! ถ่ายภาพไปทั้งหมด {count} รูป อยู่ในโฟลเดอร์ {save_dir}")