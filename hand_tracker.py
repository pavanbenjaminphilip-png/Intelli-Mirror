import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import math
import time
import os
import urllib.request

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # Remove pyautogui delay for snappier response

# ── Screen dimensions ──────────────────────────────────────────────────────────
SCREEN_W, SCREEN_H = pyautogui.size()

# Margin (pixels) cropped from each edge of the camera frame that maps to the
# full screen.  Smaller → need less hand travel.  Larger → more precision.
FRAME_R = 80

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = "hand_landmarker.task"


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe hand tracking model, please wait…")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


# ── Smoothing ──────────────────────────────────────────────────────────────────
# 1 = no smoothing (raw), higher = more lag but smoother
SMOOTHING = 3
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0


# ── Gesture thresholds ─────────────────────────────────────────────────────────
# Curl ratio (0.0=fully open, 1.0=fully curled) above which a finger counts
# as "folded".  Each finger is measured independently via its joint chain.
FINGER_CURL_THRESHOLD = 0.55

# Average curl across all 5 fingers must exceed this to declare a fist.
# (allows slightly relaxed fists to still register)
FIST_CURL_THRESHOLD = 0.55

# Minimum time (s) for a closed fist to be considered a "hold" rather than a
# transient snap.  Below this → treated as a click on release.
HOLD_THRESHOLD = 0.35

# Cooldown between two consecutive clicks (s)
CLICK_COOLDOWN = 0.4

# ── Finger joint chains (MCP / base → TIP) ────────────────────────────────────
# Each tuple: (base_idx, joint1_idx, joint2_idx, tip_idx)
# Thumb uses a different chain (CMC=1, MCP=2, IP=3, TIP=4)
FINGER_CHAINS = {
    "Thumb":  (1,  2,  3,  4),
    "Index":  (5,  6,  7,  8),
    "Middle": (9,  10, 11, 12),
    "Ring":   (13, 14, 15, 16),
    "Pinky":  (17, 18, 19, 20),
}


# ── Helpers ────────────────────────────────────────────────────────────────────
def dist(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)


def hand_center(lm):
    """
    Average of ALL 21 landmarks.
    This gives the true geometric centroid of the entire hand so the cursor
    follows the hand as a whole — not just the palm base or a single finger.
    """
    x = sum(p.x for p in lm) / len(lm)
    y = sum(p.y for p in lm) / len(lm)
    return x, y


def finger_curl_ratios(lm):
    """
    Compute a curl ratio in [0.0, 1.0] for each of the 5 fingers.

    Method:
      - Measure the straight-line distance from the finger's base (MCP)
        to its tip.  Fully extended → this is close to the sum-of-segments.
      - Divide by the total joint-chain length (sum of the 3 bone segments).
        Fully extended  → ratio ≈ 1.0   (straight line ≈ chain length)
        Fully curled    → ratio ≈ 0.3   (tip folds back near base)
      - curl = 1.0 - (straight_dist / chain_length)  →  0=open, 1=closed

    Returns a dict: {finger_name: curl_value, ...}
    """
    curls = {}
    for name, (b, j1, j2, tip) in FINGER_CHAINS.items():
        # Lengths of the three bone segments
        seg1 = dist(lm[b],  lm[j1])
        seg2 = dist(lm[j1], lm[j2])
        seg3 = dist(lm[j2], lm[tip])
        chain_len = seg1 + seg2 + seg3 + 1e-6  # avoid /0

        # Straight-line distance base → tip
        straight = dist(lm[b], lm[tip])

        # Normalised curl: 0 = open, 1 = fully curled
        curl = 1.0 - min(straight / chain_len, 1.0)
        curls[name] = curl
    return curls


def is_fist(lm):
    """
    Returns True when the average finger curl across all 5 fingers
    exceeds FIST_CURL_THRESHOLD.
    """
    curls = finger_curl_ratios(lm)
    avg_curl = sum(curls.values()) / len(curls)
    return avg_curl >= FIST_CURL_THRESHOLD


def draw_finger_bars(image, curls, h, w):
    """
    Draw a small vertical bar chart in the bottom-right corner of the
    camera window showing each finger's live curl level.
    """
    bar_w = 18
    bar_max_h = 70
    gap = 6
    names = ["Th", "Idx", "Mid", "Rng", "Pky"]
    colors = [
        (0, 200, 255),   # Thumb   – amber
        (0, 255, 100),   # Index   – green
        (255, 180, 0),   # Middle  – blue
        (255, 80, 160),  # Ring    – pink
        (80, 160, 255),  # Pinky   – orange
    ]
    start_x = w - (bar_w + gap) * 5 - 10
    base_y  = h - 12

    for i, (name, key) in enumerate(zip(names, FINGER_CHAINS.keys())):
        curl = curls[key]
        filled_h = int(curl * bar_max_h)
        bx = start_x + i * (bar_w + gap)

        # Background track
        cv2.rectangle(image,
                      (bx, base_y - bar_max_h),
                      (bx + bar_w, base_y),
                      (50, 50, 50), cv2.FILLED)
        # Filled curl amount
        if filled_h > 0:
            cv2.rectangle(image,
                          (bx, base_y - filled_h),
                          (bx + bar_w, base_y),
                          colors[i], cv2.FILLED)
        # Border
        cv2.rectangle(image,
                      (bx, base_y - bar_max_h),
                      (bx + bar_w, base_y),
                      (200, 200, 200), 1)
        # Label
        cv2.putText(image, name,
                    (bx, base_y - bar_max_h - 4),
                    cv2.FONT_HERSHEY_PLAIN, 0.9, (220, 220, 220), 1)


# ── Gesture state machine ──────────────────────────────────────────────────────
class GestureState:
    OPEN = "open"
    CLOSED = "closed"


def main():
    global prev_x, prev_y, curr_x, curr_y

    download_model()

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("═══════════════════════════════════════════")
    print("  Magic Mirror – Hand Cursor Control Active")
    print("═══════════════════════════════════════════")
    print("  🖐  Move HAND      → cursor follows")
    print("  ✊→🖐 Quick fist+open  → LEFT CLICK")
    print("  ✊ Hold closed         → MOUSE HOLD (drag)")
    print("  Press 'q' to quit")
    print("═══════════════════════════════════════════")

    gesture_state = GestureState.OPEN   # current hand state
    fist_start_time = 0.0              # when fist was first detected
    last_click_time = 0.0
    mouse_held = False                 # True while we are holding the button

    while True:
        success, image = cap.read()
        if not success:
            continue

        image = cv2.flip(image, 1)
        h, w, _ = image.shape

        # Active mapping zone rectangle
        cv2.rectangle(
            image,
            (FRAME_R, FRAME_R),
            (w - FRAME_R, h - FRAME_R),
            (180, 0, 255),
            2,
        )

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = detector.detect(mp_image)

        hand_detected = bool(results.hand_landmarks)

        if hand_detected:
            lm = results.hand_landmarks[0]

            # ── 1. Cursor movement via full-hand centroid ───────────────────
            px, py = hand_center(lm)
            fx, fy = px * w, py * h  # pixel coords in camera frame

            x_mapped = int((fx - FRAME_R) / (w - 2 * FRAME_R) * SCREEN_W)
            y_mapped = int((fy - FRAME_R) / (h - 2 * FRAME_R) * SCREEN_H)
            x_mapped = max(0, min(SCREEN_W - 1, x_mapped))
            y_mapped = max(0, min(SCREEN_H - 1, y_mapped))

            curr_x = prev_x + (x_mapped - prev_x) / SMOOTHING
            curr_y = prev_y + (y_mapped - prev_y) / SMOOTHING

            try:
                pyautogui.moveTo(int(curr_x), int(curr_y))
            except Exception:
                pass

            prev_x, prev_y = curr_x, curr_y

            # Draw hand centroid dot (green)
            cv2.circle(image, (int(fx), int(fy)), 10, (0, 255, 80), cv2.FILLED)

            # ── 2. Per-finger curl + fist detection ────────────────────────
            curls    = finger_curl_ratios(lm)
            fist_now = is_fist(lm)
            now      = time.time()

            if fist_now and gesture_state == GestureState.OPEN:
                # Transition: open → closed
                gesture_state  = GestureState.CLOSED
                fist_start_time = now

            elif not fist_now and gesture_state == GestureState.CLOSED:
                # Transition: closed → open
                held_duration = now - fist_start_time

                if mouse_held:
                    pyautogui.mouseUp(button="left")
                    mouse_held = False
                    print("MOUSE RELEASED")
                    cv2.putText(
                        image, "RELEASED", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2,
                    )
                elif held_duration < HOLD_THRESHOLD:
                    # Quick snap → click
                    if now - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = now
                        print("CLICK!")
                        cv2.circle(image, (int(fx), int(fy)), 22, (0, 255, 255), cv2.FILLED)

                gesture_state = GestureState.OPEN

            elif fist_now and gesture_state == GestureState.CLOSED:
                # Still closed — check if we should start holding
                held_duration = now - fist_start_time
                if held_duration >= HOLD_THRESHOLD and not mouse_held:
                    pyautogui.mouseDown(button="left")
                    mouse_held = True
                    print("MOUSE HELD")

                # Hold-progress bar (bottom-left)
                bar_len = min(180, int((now - fist_start_time) / HOLD_THRESHOLD * 180))
                bar_color = (0, 165, 255) if mouse_held else (0, 0, 255)
                cv2.rectangle(image, (20, h - 40), (20 + bar_len, h - 20), bar_color, cv2.FILLED)
                cv2.rectangle(image, (20, h - 40), (200, h - 20), (200, 200, 200), 2)
                cv2.putText(image, "HOLD" if mouse_held else "holding...",
                            (20, h - 44), cv2.FONT_HERSHEY_PLAIN, 1.0, bar_color, 1)

            # ── 3. Per-finger curl bars (bottom-right) ──────────────────────
            draw_finger_bars(image, curls, h, w)

            # ── 4. HUD state label ──────────────────────────────────────────
            avg_curl   = sum(curls.values()) / len(curls)
            state_label = "FIST (HOLD)" if mouse_held else ("FIST" if fist_now else "OPEN")
            state_color = (0, 165, 255) if mouse_held else ((0, 80, 255) if fist_now else (0, 220, 80))
            cv2.putText(image, state_label, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_color, 2)
            cv2.putText(image, f"curl:{avg_curl:.2f}", (20, 65),
                        cv2.FONT_HERSHEY_PLAIN, 1.2, (200, 200, 200), 1)

        else:
            # No hand – release any held button safely
            if mouse_held:
                pyautogui.mouseUp(button="left")
                mouse_held = False
                print("Hand lost – MOUSE RELEASED")
            gesture_state = GestureState.OPEN

            cv2.putText(
                image, "No hand detected", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 80, 80), 2,
            )

        cv2.imshow("Magic Mirror – Hand Cursor Control", image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if mouse_held:
        pyautogui.mouseUp(button="left")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
