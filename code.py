import math
import os
import subprocess
import threading
import time


os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


import cv2
import mediapipe as mp
import numpy as np


# Force FFmpeg/OpenCV à lire le flux RTSP d'entrée en TCP (plus fiable que l'UDP)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


# --- Configuration générale ---
VIDEO_SOURCE = "rtsp://pi:pi@127.0.0.1:8554/cam"
RTSP_OUTPUT = "rtsp://pi:pi@192.168.43.181:8554/cam_out"
PIZZA_IMAGE_PATH = "pizza.png"


# Résolution et cadence de sortie adaptées au Raspberry Pi 5
OUT_WIDTH = 960
OUT_HEIGHT = 540
TARGET_FPS = 15.0


MIN_ZOOM = 1.0
MAX_ZOOM = 3.0
ZOOM_STEP = 0.06
PEACE_COOLDOWN = 1.0
TOGGLE_COOLDOWN = 1.0




class CameraReader:
    """Lit la caméra en continu dans un thread dédié et conserve uniquement la dernière frame."""


    def __init__(self, cap):
        self.cap = cap
        self._lock = threading.Lock()
        self._latest_frame = None
        self._has_new_frame = False
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)


    def start(self):
        self._thread.start()


    def stop(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


    def _reader_loop(self):
        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue


            with self._lock:
                self._latest_frame = frame
                self._has_new_frame = True


    def get_latest_frame(self, consume=False):
        """Retourne la dernière frame disponible (ou None si aucune frame reçue)."""
        with self._lock:
            if self._latest_frame is None:
                return None, False
            if consume and not self._has_new_frame:
                return self._latest_frame.copy(), False
            frame_copy = self._latest_frame.copy()
            self._has_new_frame = False
            return frame_copy, True




def init_camera(source):
    """Initialise et retourne la capture vidéo OpenCV."""
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(source, cv2.CAP_ANY)


    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {source}")


    # Réduit le tampon interne pour limiter la latence et vérifie la valeur appliquée
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    applied_buf = cap.get(cv2.CAP_PROP_BUFFERSIZE)
    print(f"CAP_PROP_BUFFERSIZE demandé=1, effectif={applied_buf}")
    return cap




def stop_camera(reader, cap):
    """Arrête proprement le thread de lecture et libère la capture vidéo."""
    if reader is not None:
        reader.stop()
    if cap is not None and cap.isOpened():
        cap.release()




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




def load_pizza_overlay(path, target_size=(180, 180)):
    """Charge l'image de pizza (avec canal alpha si disponible) et la redimensionne."""
    if not os.path.exists(path):
        print(f"Attention : image '{path}' introuvable.")
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Attention : impossible de charger '{path}'.")
        return None
    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)




def get_finger_states(landmarks):
    """Détermine quels doigts (index, majeur, annulaire, auriculaire) sont levés."""
    fingers_tip_ids = [8, 12, 16, 20]
    fingers_pip_ids = [6, 10, 14, 18]
    finger_names = ["index", "middle", "ring", "pinky"]


    states = {}
    for name, tip_id, pip_id in zip(finger_names, fingers_tip_ids, fingers_pip_ids):
        states[name] = landmarks[tip_id].y < landmarks[pip_id].y
    return states




def _distance_2d(p1, p2):
    """Calcule la distance euclidienne 2D entre deux repères MediaPipe."""
    return math.hypot(p1.x - p2.x, p1.y - p2.y)




def is_thumbs_up_gesture(landmarks):
    """Détecte le geste pouce vers le haut : pouce (4) haut et autres doigts repliés."""
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]
    wrist = landmarks[0]


    states = get_finger_states(landmarks)
    other_fingers_folded = not any(states.values())


    thumb_pointing_up = (
        thumb_tip.y < thumb_mcp.y - 0.04
        and thumb_tip.y < wrist.y
    )


    return thumb_pointing_up and other_fingers_folded




def is_thumbs_down_gesture(landmarks):
    """Détecte le geste pouce vers le bas : pouce (4) bas et autres doigts repliés."""
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]
    wrist = landmarks[0]


    states = get_finger_states(landmarks)
    other_fingers_folded = not any(states.values())


    thumb_pointing_down = (
        thumb_tip.y > thumb_mcp.y + 0.04
        and thumb_tip.y > wrist.y
    )


    return thumb_pointing_down and other_fingers_folded




def is_ok_gesture(landmarks):
    """Détecte le geste OK : pouce (4) et index (8) joints, majeur/annulaire/auriculaire levés."""
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    circle_dist = _distance_2d(thumb_tip, index_tip)


    hand_scale = max(_distance_2d(landmarks[0], landmarks[9]), 1e-5)
    normalized_dist = circle_dist / hand_scale


    states = get_finger_states(landmarks)
    other_fingers_up = states["middle"] and states["ring"] and states["pinky"]


    return normalized_dist < 0.35 and other_fingers_up




def detect_gesture(hand_landmarks):
    """Identifie les gestes 'thumbs_up', 'thumbs_down', 'ok', 'peace', 'fist' ou 'open'."""
    lm = hand_landmarks.landmark


    if is_thumbs_up_gesture(lm):
        return "thumbs_up"
    if is_thumbs_down_gesture(lm):
        return "thumbs_down"
    if is_ok_gesture(lm):
        return "ok"


    states = get_finger_states(lm)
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




def overlay_pizza(frame, pizza_img, x=20, y=60):
    """Superpose l'image de la pizza sur la frame à la position (x, y)."""
    if pizza_img is None:
        return frame


    h, w = pizza_img.shape[:2]
    fh, fw = frame.shape[:2]


    if x >= fw or y >= fh or x + w <= 0 or y + h <= 0:
        return frame


    x1_src = max(0, -x)
    y1_src = max(0, -y)
    x2_src = min(w, fw - x)
    y2_src = min(h, fh - y)


    x1_dst = max(0, x)
    y1_dst = max(0, y)
    x2_dst = x1_dst + (x2_src - x1_src)
    y2_dst = y1_dst + (y2_src - y1_src)


    sub_pizza = pizza_img[y1_src:y2_src, x1_src:x2_src]
    roi = frame[y1_dst:y2_dst, x1_dst:x2_dst]


    if sub_pizza.shape[2] == 4:
        alpha = sub_pizza[:, :, 3:4] / 255.0
        pizza_bgr = sub_pizza[:, :, :3]
        blended = (alpha * pizza_bgr + (1.0 - alpha) * roi).astype(frame.dtype)
        frame[y1_dst:y2_dst, x1_dst:x2_dst] = blended
    else:
        frame[y1_dst:y2_dst, x1_dst:x2_dst] = sub_pizza


    return frame




def draw_hud(frame, zoom_factor, black_and_white, gesture, camera_active):
    """Affiche l'état caméra, le mode couleur/N&B, le zoom et le geste détecté."""
    cam_label = "ON" if camera_active else "OFF"
    mode_label = "Noir & Blanc" if black_and_white else "Couleur"
    gesture_label = gesture if gesture else "Aucun"
    info_text = (
        f"Cam: {cam_label} | Mode: {mode_label} | "
        f"Zoom: {zoom_factor:.2f}x | Geste: {gesture_label}"
    )


    cv2.putText(
        frame,
        info_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0) if camera_active else (0, 165, 255),
        2,
        cv2.LINE_AA,
    )
    return frame




def make_off_frame(width, height, zoom_factor, black_and_white):
    """Génère une trame de veille lorsque la caméra est en pause."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        "CAMERA EN VEILLE - Pouce vers le haut pour rallumer",
        (20, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 165, 255),
        2,
        cv2.LINE_AA,
    )
    return draw_hud(frame, zoom_factor, black_and_white, "thumbs_down", camera_active=False)




def main():
    """Boucle principale : gère la veille caméra, détecte les gestes et publie en RTSP."""
    cap = init_camera(VIDEO_SOURCE)
    reader = CameraReader(cap)
    reader.start()


    ffmpeg_proc = init_ffmpeg_pusher(RTSP_OUTPUT, OUT_WIDTH, OUT_HEIGHT, TARGET_FPS)
    detector, mp_hands, mp_draw = init_hand_detector()
    pizza_overlay = load_pizza_overlay(PIZZA_IMAGE_PATH)


    camera_active = True
    zoom_factor = 1.0
    black_and_white = False
    last_peace_time = 0.0
    last_toggle_time = 0.0
    frame_interval = 1.0 / TARGET_FPS


    try:
        while True:
            loop_start = time.time()
            now = time.time()


            frame, is_new = reader.get_latest_frame(consume=True)
            if frame is None or not is_new:
                if not camera_active:
                    output_frame = make_off_frame(OUT_WIDTH, OUT_HEIGHT, zoom_factor, black_and_white)
                    if ffmpeg_proc.poll() is not None:
                        print("ffmpeg s'est arrêté de manière inattendue.")
                        break
                    ffmpeg_proc.stdin.write(output_frame.tobytes())
                time.sleep(0.005)
                continue


            frame = cv2.resize(frame, (OUT_WIDTH, OUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
            frame = cv2.flip(frame, 1)


            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb_frame)


            current_gesture = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                current_gesture = detect_gesture(hand_landmarks)


                if not camera_active:
                    if current_gesture == "thumbs_up" and (now - last_toggle_time) >= TOGGLE_COOLDOWN:
                        print("Geste pouce vers le haut détecté : réactivation de la caméra.")
                        camera_active = True
                        last_toggle_time = now
                else:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                    )
                    if current_gesture == "thumbs_down" and (now - last_toggle_time) >= TOGGLE_COOLDOWN:
                        print("Geste pouce vers le bas détecté : mise en veille de la caméra.")
                        camera_active = False
                        last_toggle_time = now
                    elif current_gesture == "peace" and (now - last_peace_time) >= PEACE_COOLDOWN:
                        black_and_white = not black_and_white
                        last_peace_time = now
                    elif current_gesture == "fist":
                        zoom_factor = min(MAX_ZOOM, zoom_factor + ZOOM_STEP)
                    elif current_gesture == "open":
                        zoom_factor = max(MIN_ZOOM, zoom_factor - ZOOM_STEP)


            if not camera_active:
                output_frame = make_off_frame(OUT_WIDTH, OUT_HEIGHT, zoom_factor, black_and_white)
            else:
                output_frame = apply_zoom(frame, zoom_factor)
                output_frame = apply_color_mode(output_frame, black_and_white)
                output_frame = draw_hud(
                    output_frame,
                    zoom_factor,
                    black_and_white,
                    current_gesture,
                    camera_active=True,
                )
                if current_gesture == "ok":
                    output_frame = overlay_pizza(
                        output_frame,
                        pizza_overlay,
                        x=OUT_WIDTH - 200,
                        y=20,
                    )


            if ffmpeg_proc.poll() is not None:
                print("ffmpeg s'est arrêté de manière inattendue.")
                break


            ffmpeg_proc.stdin.write(output_frame.tobytes())


            elapsed = time.time() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)


    except KeyboardInterrupt:
        print("Arrêt demandé par l'utilisateur.")
    finally:
        stop_camera(reader, cap)
        detector.close()
        if ffmpeg_proc.stdin:
            try:
                ffmpeg_proc.stdin.close()
            except BrokenPipeError:
                pass
        ffmpeg_proc.wait()




if __name__ == "__main__":
    main()



