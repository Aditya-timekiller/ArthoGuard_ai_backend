import cv2
import math
import mediapipe as mp

# Initialize MediaPipe globally so it doesn't reload for every frontend request
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)
mp_draw = mp.solutions.drawing_utils

def calculate_angle(hip, knee, ankle):
    radians = math.atan2(ankle.y - knee.y, ankle.x - knee.x) - math.atan2(hip.y - knee.y, hip.x - knee.x)
    angle = abs(radians * 180.0 / math.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def process_single_image(input_path, output_path):
    # 1. Read the exact image requested
    img = cv2.imread(input_path)
    if img is None:
        return {"status": "error", "message": "Image not found or could not be read"}

    # 2. Process with MediaPipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(img_rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        landmarks = results.pose_landmarks.landmark
        
        # Grab Right Leg Landmarks
        hip = landmarks[24]
        knee = landmarks[26]
        ankle = landmarks[28]
        
        # Calculate Angle
        angle = calculate_angle(hip, knee, ankle)
        
        # Draw the angle on the picture
        cv2.putText(img, f"Angle: {int(angle)} deg", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)

        # 3. Save the image silently instead of opening a window
        cv2.imwrite(output_path, img)

        # 4. Return the data as a clean dictionary
        return {
            "status": "success",
            "angle": round(angle, 2),
            "saved_image_path": output_path
        }
    else:
        return {"status": "error", "message": "No human pose detected in the image"}

# --- TEST BLOCK ---
# --- TEST BLOCK ---
if __name__ == "__main__":
    # The file name inside these quotes MUST match the image file in your folder
    result = process_single_image("test_pose.jpg", "processed_result.jpg")
    print("Engine Output:", result)