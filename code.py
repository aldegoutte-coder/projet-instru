import os
import subprocess
import time
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import mediapipe as mp

# Force FFmpeg/OpenCV à lire le flux RTSP d'entrée en TCP (plus fiable que l'UDP)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# --- Configuration générale ---
VIDEO_SOURCE = "rtsp://pi:pi@127.0.0.1:8554/cam"
RTSP_OUTPUT = "rtsp://pi:pi@192.168.43.181:8554/cam_out"

# Résolution et cadence de sortie adaptées au Raspberry Pi 5
OUT_WIDTH = 960
OUT_HEIGHT = 540
TARGET_FPS = 15.0

MIN_ZOOM = 1.0
MAX_ZOOM = 3.0
ZOOM_STEP = 0.06
PEACE_COOLDOWN = 1.0


def init_camera(source):
    """Initialise et retourne la capture vidéo OpenCV."""
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {source}")
    # Réduit le tampon interne pour limiter la latence
    #cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def init_ffmpeg_pusher(rtsp_url, width, height, fps):
    """Démarre ffmpeg en TCP avec une cadence maîtrisée et moins de logs verbeux."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "warning",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-tune", "zerolatency",
        "-b:v", "1500k",
        "-maxrate", "1500k",
        "-bufsize", "3000k",
        "-g", str(int(fps)),
        "-pix_fmt", "yuv420p",
        "-rtsp_transport", "tcp",
        "-f", "rtsp",
        rtsp_url,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def init_hand_detector():
    """Initialise le détecteur MediaPipe Hands (model_complexity=0 pour plus de rapidité)."""
    mp_hands = mp.solutions.hands
    detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    mp_draw = mp.solutions.drawing_utils
    return detector, mp_hands, mp_draw


def get_finger_states(landmarks):
    """Détermine quels doigts (index, majeur, annulaire, auriculaire) sont levés."""
    fingers_tip_ids = [8, 12, 16, 20]
    fingers_pip_ids = [6, 10, 14, 18]
    finger_names = ["index", "middle", "ring", "pinky"]

    states = {}
    for name, tip_id, pip_id in zip(finger_names, fingers_tip_ids, fingers_pip_ids):
        states[name] = landmarks[tip_id].y < landmarks[pip_id].y
    return states


def detect_gesture(hand_landmarks):
    """Identifie les gestes 'peace', 'fist' ou 'open' à partir des repères de la main."""
    states = get_finger_states(hand_landmarks.landmark)
    extended_count = sum(states.values())

    if states["index"] and states["middle"] and not states["ring"] and not states["pinky"]:
        return "peace"
    if extended_count == 0:
        return "fist"
    if extended_count == 4:
        return "open"
    return None


def apply_zoom(frame, zoom_factor):
    """Applique un zoom numérique centré en conservant la taille de la frame."""
    if zoom_factor <= 1.0:
        return frame

    height, width = frame.shape[:2]
    new_w = int(width / zoom_factor)
    new_h = int(height / zoom_factor)

    x1 = max(0, (width - new_w) // 2)
    y1 = max(0, (height - new_h) // 2)
    x2 = min(width, x1 + new_w)
    y2 = min(height, y1 + new_h)

    cropped = frame[y1:y2, x1:x2]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_color_mode(frame, black_and_white):
    """Convertit l'image en noir et blanc (sur 3 canaux BGR) ou la laisse en couleur."""
    if not black_and_white:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_hud(frame, zoom_factor, black_and_white, gesture):
    """Affiche le mode couleur/N&B, le niveau de zoom et le geste détecté."""
    mode_label = "Noir & Blanc" if black_and_white else "Couleur"
    gesture_label = gesture if gesture else "Aucun"
    info_text = f"Mode: {mode_label} | Zoom: {zoom_factor:.2f}x | Geste: {gesture_label}"

    cv2.putText(
        frame,
        info_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return frame


def main():
    """Boucle principale : capture, détecte les gestes, applique les effets et publie en RTSP."""
    cap = init_camera(VIDEO_SOURCE)
    ffmpeg_proc = init_ffmpeg_pusher(RTSP_OUTPUT, OUT_WIDTH, OUT_HEIGHT, TARGET_FPS)
    detector, mp_hands, mp_draw = init_hand_detector()

    zoom_factor = 1.0
    black_and_white = False
    last_peace_time = 0.0
    frame_interval = 1.0 / TARGET_FPS

    try:
        while True:
            loop_start = time.time()

            ret, frame = cap.read()
            if not ret:
                print("Erreur de lecture de la frame vidéo.")
                time.sleep(0.1)
                continue

            # Redimensionne tôt pour alléger le traitement MediaPipe et les filtres
            frame = cv2.resize(frame, (OUT_WIDTH, OUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb_frame)

            current_gesture = None
            now = time.time()

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                )
                current_gesture = detect_gesture(hand_landmarks)

                if current_gesture == "peace" and (now - last_peace_time) >= PEACE_COOLDOWN:
                    black_and_white = not black_and_white
                    last_peace_time = now
                elif current_gesture == "fist":
                    zoom_factor = min(MAX_ZOOM, zoom_factor + ZOOM_STEP)
                elif current_gesture == "open":
                    zoom_factor = max(MIN_ZOOM, zoom_factor - ZOOM_STEP)

            output_frame = apply_zoom(frame, zoom_factor)
            output_frame = apply_color_mode(output_frame, black_and_white)
            output_frame = draw_hud(output_frame, zoom_factor, black_and_white, current_gesture)

            if ffmpeg_proc.poll() is not None:
                print("ffmpeg s'est arrêté de manière inattendue.")
                break

            ffmpeg_proc.stdin.write(output_frame.tobytes())

            # Respecte la cadence cible pour éviter d'engorger le pipe et le CPU
            elapsed = time.time() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    except KeyboardInterrupt:
        print("Arrêt demandé par l'utilisateur.")
    finally:
        cap.release()
        detector.close()
        if ffmpeg_proc.stdin:
            try:
                ffmpeg_proc.stdin.close()
            except BrokenPipeError:
                pass
        ffmpeg_proc.wait()


if __name__ == "__main__":
    main()





