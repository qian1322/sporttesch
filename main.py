import mediapipe as mp
import cv2
import numpy as np

def calculate_angle(a, b, c):
    """计算三点之间的角度（b为顶点）"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

mp_pose = mp.solutions.pose
cap = cv2.VideoCapture("basketball.mp4")

with mp_pose.Pose() as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            # 提取右肘角度（肩-肘-腕）
            shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                        lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            elbow    = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                        lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            wrist    = [lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                        lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
            
            elbow_angle = calculate_angle(shoulder, elbow, wrist)
            print(f"肘部角度: {elbow_angle:.1f}°")