import cv2
import numpy as np
import tensorflow as tf  # Or 'tflite_runtime.interpreter'
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter

# --- CONFIGURATION ---
VIDEO_PATH = "highway.mp4"
MODEL_PATH = "model.tflite"
EI_WINDOW_SIZE = 30
LABELS = ["brake", "normal", "swerve"]

# --- REAL-TIME THRESHOLDS & STREAKS (more relaxed swerve) ---
THRESH_SWERVE = 0.995
MARGIN_SWERVE = 0.30
STREAK_SWERVE = 10            # increased streak
MARGIN_STRICT = 0.22          # NEW strict margin
MIN_LATERAL_SPEED = 0.40      # NEW: must move sideways
MIN_LATERAL_ACCEL = 0.85      # NEW: strong sideways accel

THRESH_BRAKE = 0.80
STREAK_BRAKE = 2

THRESH_NORMAL = 0.55

HOLD_FRAMES = 25

# --- PHYSICS ENGINE (Kalman Filter) ---
class CarPhysics:
    def __init__(self):
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.dt = 1 / 30

        self.kf.F = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        self.kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        self.kf.P *= 1000
        self.kf.R *= 7
        self.kf.Q *= 0.05

        self.history = []

    def update(self, z):
        self.kf.predict()
        self.kf.update(z)

        vx = self.kf.x[2].item()
        vy = self.kf.x[3].item()
        ax, ay = 0.0, 0.0

        if len(self.history) > 0:
            prev = self.history[-1]
            ax = (vx - prev['vx']) / self.dt
            ay = (vy - prev['vy']) / self.dt

        point = {'vx': vx, 'vy': vy, 'ax': ax, 'ay': ay}
        self.history.append(point)

        if len(self.history) > EI_WINDOW_SIZE:
            self.history.pop(0)

        return point

# --- MAIN SYSTEM ---
def main():
    print("Loading Models...")
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        input_idx = input_details[0]['index']
        output_idx = output_details[0]['index']

        input_scale, input_zero_point = input_details[0]['quantization']
        is_quantized = (input_scale != 0.0)

        yolo = YOLO('yolov8n.pt')

    except Exception as e:
        print(f"Error loading models: {e}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("CRITICAL ERROR: Cannot open video")
        return

    trackers = {}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break

        results = yolo.track(frame, persist=True, verbose=False, classes=[2, 7])

        if results[0].boxes.id is not None:
            ids = results[0].boxes.id.int().cpu().numpy()
            boxes = results[0].boxes.xywh.cpu().numpy()

            for track_id, box in zip(ids, boxes):
                x, y, w, h = box

                if track_id not in trackers:
                    trackers[track_id] = {
                        'physics': CarPhysics(),
                        'swerve_streak': 0,
                        'brake_streak': 0,
                        'last_label': 'normal',
                        'last_label_age': 0
                    }

                entry = trackers[track_id]
                phys = entry['physics'].update([x, y])
                buffer_size = len(entry['physics'].history)

                label_text = "normal"
                color = (0, 255, 0)

                if buffer_size == EI_WINDOW_SIZE:
                    raw_data = []
                    for p in entry['physics'].history:
                        raw_data.extend([p['vx'], p['vy'], p['ax'], p['ay']])

                    if is_quantized:
                        inp = [(v / input_scale) + input_zero_point for v in raw_data]
                        inp = [max(-128, min(127, int(v))) for v in inp]
                        tensor = np.array([inp], dtype=np.int8)
                    else:
                        tensor = np.array([raw_data], dtype=np.float32)

                    interpreter.set_tensor(input_idx, tensor)
                    interpreter.invoke()
                    output = interpreter.get_tensor(output_idx)[0]

                    brake_conf = float(output[0])
                    normal_conf = float(output[1])
                    swerve_conf = float(output[2])

                    if is_quantized:
                        brake_conf = (brake_conf + 128) / 255.0
                        normal_conf = (normal_conf + 128) / 255.0
                        swerve_conf = (swerve_conf + 128) / 255.0

                    vx = phys['vx']
                    vy = phys['vy']
                    ax = phys['ax']
                    ay = phys['ay']

                    # --- Strict SWERVE check ---
                    strong_swerve = (
                        swerve_conf > THRESH_SWERVE and
                        (swerve_conf - normal_conf) > MARGIN_STRICT and
                        (swerve_conf - brake_conf) > MARGIN_STRICT and
                        abs(vy) > MIN_LATERAL_SPEED and
                        abs(ay) > MIN_LATERAL_ACCEL
                    )

                    entry['swerve_streak'] = entry['swerve_streak'] + 1 if strong_swerve else 0
                    entry['brake_streak'] = entry['brake_streak'] + 1 if brake_conf > THRESH_BRAKE else 0

                    # --- Decision with hold and smoothing ---
                    if entry['swerve_streak'] >= STREAK_SWERVE:
                        entry['last_label'] = 'swerve'
                        entry['last_label_age'] = HOLD_FRAMES
                        entry['swerve_streak'] = 0
                        entry['brake_streak'] = 0
                    elif entry['brake_streak'] >= STREAK_BRAKE:
                        entry['last_label'] = 'brake'
                        entry['last_label_age'] = HOLD_FRAMES
                        entry['swerve_streak'] = 0
                        entry['brake_streak'] = 0
                    elif normal_conf > THRESH_NORMAL:
                        if entry['last_label_age'] <= 0:
                            entry['last_label'] = 'normal'
                            entry['swerve_streak'] = 0
                            entry['brake_streak'] = 0

                    # Update hold counter
                    if entry['last_label_age'] > 0:
                        entry['last_label_age'] -= 1

                    # Set label for display
                    label_text = entry['last_label']
                    if label_text == 'swerve':
                        color = (0,165,255)
                        label_text += f" ({int(swerve_conf*100)}%)"
                    elif label_text == 'brake':
                        color = (0,0,255)
                        label_text += f" ({int(brake_conf*100)}%)"
                    else:
                        color = (0,255,0)
                        label_text += f" ({int(normal_conf*100)}%)"

                # Draw
                cv2.putText(frame, label_text, (int(x), int(y-20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.rectangle(frame,
                              (int(x-w/2), int(y-h/2)),
                              (int(x+w/2), int(y+h/2)),
                              color, 2)

        cv2.imshow("ADAS Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
