# Primera prueba: abrir el video con OpenCV
import cv2

cap = cv2.VideoCapture("video.mp4")

if not cap.isOpened():
    print("No pude abrir el video")
else:
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("fps:", fps)
    print("frames:", n_frames)
    print("duracion (s):", n_frames / fps)

cap.release()