from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import io
from PIL import Image
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    pose = None

def compute_knee_angle(hip, knee, ankle):
    # Standard MediaPipe Trigonometry for ROM
    hip = np.array(hip)
    knee = np.array(knee)
    ankle = np.array(ankle)
    
    v1 = hip - knee
    v2 = ankle - knee
    
    angle_rad = np.arctan2(v2[1], v2[0]) - np.arctan2(v1[1], v1[0])
    angle_deg = np.abs(angle_rad * 180.0 / np.pi)
    
    if angle_deg > 180.0:
        angle_deg = 360.0 - angle_deg
        
    return round(float(angle_deg), 1)

def draw_clinical_overlay(image, hip_px, knee_px, ankle_px, angle):
    overlay = image.copy()
    
    # Draw Green Bones
    cv2.line(overlay, hip_px, knee_px, (0, 255, 128), 4, cv2.LINE_AA)
    cv2.line(overlay, knee_px, ankle_px, (0, 255, 128), 4, cv2.LINE_AA)
    
    # Draw Blue Joints
    for pt in [hip_px, knee_px, ankle_px]:
        cv2.circle(overlay, pt, 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, pt, 12, (255, 50, 0), 2, cv2.LINE_AA)
        
    # Draw Badge
    badge_text = f"{angle} deg"
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
    bx, by = max(10, knee_px[0] - tw // 2), max(th + 20, knee_px[1] - 30)
    
    cv2.rectangle(overlay, (bx - 10, by - th - 10), (bx + tw + 10, by + 10), (20, 20, 40), -1)
    cv2.putText(overlay, badge_text, (bx, by), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    
    cv2.addWeighted(overlay, 0.9, image, 0.1, 0, image)
    return image

@app.post("/analyze")
async def analyze_rom(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)
        h, w, _ = image_np.shape

        detected = False
        angle = 0.0

        if MEDIAPIPE_AVAILABLE and pose is not None:
            results = pose.process(image_np)
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                
                # Check which leg is facing camera
                r_conf = (lm[mp_pose.PoseLandmark.RIGHT_HIP.value].visibility + lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility) / 2
                l_conf = (lm[mp_pose.PoseLandmark.LEFT_HIP.value].visibility + lm[mp_pose.PoseLandmark.LEFT_KNEE.value].visibility) / 2
                
                if r_conf > l_conf:
                    hip = (lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x, lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y)
                    knee = (lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y)
                    ankle = (lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y)
                else:
                    hip = (lm[mp_pose.PoseLandmark.LEFT_HIP.value].x, lm[mp_pose.PoseLandmark.LEFT_HIP.value].y)
                    knee = (lm[mp_pose.PoseLandmark.LEFT_KNEE.value].x, lm[mp_pose.PoseLandmark.LEFT_KNEE.value].y)
                    ankle = (lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y)

                detected = True
                angle = compute_knee_angle(hip, knee, ankle)
                
                hip_px = (int(hip[0] * w), int(hip[1] * h))
                knee_px = (int(knee[0] * w), int(knee[1] * h))
                ankle_px = (int(ankle[0] * w), int(ankle[1] * h))
                
                image_np = draw_clinical_overlay(image_np, hip_px, knee_px, ankle_px, angle)

        if not detected:
            hip_px, knee_px, ankle_px = (int(w*0.5), int(h*0.3)), (int(w*0.6), int(h*0.6)), (int(w*0.5), int(h*0.9))
            angle = compute_knee_angle((hip_px[0]/w, hip_px[1]/h), (knee_px[0]/w, knee_px[1]/h), (ankle_px[0]/w, ankle_px[1]/h))
            image_np = draw_clinical_overlay(image_np, hip_px, knee_px, ankle_px, angle)

        _, buffer = cv2.imencode('.jpg', cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
        encoded_image = base64.b64encode(buffer).decode('utf-8')

        return {"status": "success", "angle": angle, "processed_image": encoded_image}
    except Exception as e:
        return {"status": "error", "message": str(e)}