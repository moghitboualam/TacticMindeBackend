# ============================================================
# CONFIGURATION
# ============================================================
import uuid
import os
VIDEO_PATH   = "match.mp4"
OUTPUT_VIDEO = "tracking_v4.mp4"
OUTPUT_CSV   = "tracking_v4.csv"
REPORT_DIR   = "report_v4"
MODEL_NAME   = "yolov8x.pt"

MATCH_ID    = f"match_{uuid.uuid4().hex[:8]}"
TEAM_HOME   = "Équipe A"
TEAM_AWAY   = "Équipe B"
COMPETITION = "Championnat"
SQUAD_JSON  = "squad.json"

FIELD_LENGTH_M = 105.0
FIELD_WIDTH_M  = 68.0
PITCH_SCALE    = 8

CONF = 0.30
IOU  = 0.45

CALIB_FRAMES_RATIO = 0.05
CALIB_FRAMES_MIN   = 20
CALIB_FRAMES_MAX   = 120

BALL_POSSESSION_DIST_M = 2.0
OCR_EVERY_N_FRAMES     = 30

# Fichier cache calibration homographie
HOMOGRAPHY_CACHE = "homography_cache.json"

os.makedirs(REPORT_DIR, exist_ok=True)

TELEMETRY_CONFIG = dict(
    warmup_frames = 8,
    smooth_window = 5,
    use_savgol    = True,
    savgol_poly   = 2,
    max_speed_kmh = 37.0,
    deadzone_m    = 0.40,
    ema_alpha     = 0.40,
)
