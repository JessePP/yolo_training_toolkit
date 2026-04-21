"""
Detekcja YOLO w czasie rzeczywistym
- Robi screenshoty monitora 1
- Wyświetla wyniki na monitorze 0

Wymagania:
  pip install ultralytics mss opencv-python pillow

Użycie:
  python detect_realtime.py
"""

import cv2
import numpy as np
import mss
import time
from ultralytics import YOLO


# ── KONFIGURACJA ──────────────────────────────────────────────────────────────
MODEL_PATH  = r"C:\Users\X\OneDrive\Pulpit\screeny\runs\train\scrap_v1\weights\best.pt"
MONITOR_SRC = 1        # monitor do screenshota (mss: 1=pierwszy, 2=drugi)
MONITOR_DST = 2        # monitor do wyświetlania okna (mss: 1=pierwszy, 2=drugi)
CONF        = 0.35     # minimalny próg pewności detekcji
FPS_LIMIT   = 10       # maks. klatek na sekundę (zmniejsz jeśli wolno)
WINDOW_NAME = "YOLO - Detekcja złomu"
# ─────────────────────────────────────────────────────────────────────────────

# Kolory dla każdej klasy (BGR)
COLORS = {
    0: (0,  200, 255),   # scrap 1 – pomarańczowy
    1: (0,  255,  80),   # scrap 2 – zielony
    2: (80,  80, 255),   # scrap 3 – czerwony
}


def draw_detections(frame, results):
    """Rysuje bbox i etykiety na klatce"""
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            color = COLORS.get(cls_id, (255, 255, 255))
            label = f"{result.names[cls_id]} {conf:.0%}"

            # Bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Tło etykiety
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

            # Tekst etykiety
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


def main():
    print(f"Ładowanie modelu: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("Model załadowany!")

    with mss.mss() as sct:
        monitors = sct.monitors
        print(f"Dostępne monitory: {len(monitors) - 1}")
        for i, m in enumerate(monitors[1:], 1):
            print(f"  Monitor {i}: {m['width']}x{m['height']} @ ({m['left']}, {m['top']})")

        if MONITOR_SRC > len(monitors) - 1 or MONITOR_DST > len(monitors) - 1:
            print(f"BŁĄD: Monitor {MONITOR_SRC} lub {MONITOR_DST} nie istnieje! Masz {len(monitors)-1} monitorów.")
            return

        monitor = monitors[MONITOR_SRC]
        print(f"\nScreenshot z monitora {MONITOR_SRC}: {monitor['width']}x{monitor['height']}")
        print(f"Wyświetlanie na monitorze {MONITOR_DST} (okno: {WINDOW_NAME})")
        print("Naciśnij Q aby zakończyć\n")

        # Ustaw okno na monitorze docelowym
        dst_mon = monitors[MONITOR_DST]
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WINDOW_NAME, dst_mon["left"] + 50, dst_mon["top"] + 50)
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)

        frame_time = 1.0 / FPS_LIMIT
        fps_counter = []

        while True:
            t_start = time.time()

            # Screenshot monitora źródłowego
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # Detekcja YOLO
            results = model(frame, conf=CONF, verbose=False)

            # Rysuj detekcje
            frame = draw_detections(frame, results)

            # FPS counter
            fps_counter.append(time.time() - t_start)
            if len(fps_counter) > 30:
                fps_counter.pop(0)
            fps = 1.0 / (sum(fps_counter) / len(fps_counter))

            # Info na ekranie
            n_det = sum(len(r.boxes) for r in results if r.boxes is not None)
            cv2.putText(frame, f"FPS: {fps:.1f}  |  Detekcje: {n_det}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"Monitor {MONITOR_SRC} -> Monitor 0",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # Wyświetl
            cv2.imshow(WINDOW_NAME, frame)

            # Limit FPS
            elapsed = time.time() - t_start
            wait_ms = max(1, int((frame_time - elapsed) * 1000))
            if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()
    print("Zakończono.")


if __name__ == "__main__":
    main()
