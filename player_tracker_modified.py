# =============================================================================
# main.py — v8  PIPELINE TACTIQUE COMPLET ET FINAL
#
# Modules branchés :
#   ✅ PassDetector       — passes + interceptions
#   ✅ ShotDetector       — tirs (corrigé vitesse + équipe)
#   ✅ CrossDetector      — centres (nouveau)
#   ✅ xGCalculator       — Expected Goals géométrique (nouveau)
#   ✅ PressingAnalyzer   — intensité pressing (nouveau)
#   ✅ LineDistanceAnalyzer — distance inter-lignes (nouveau)
#   ✅ FormationEstimator — formations (branché)
#   ✅ ZoneAnalyzer       — occupation zones (branché)
#   ✅ DuelDetector       — duels sol/aérien (branché)
#   ✅ TeamCompactness    — largeur/profondeur/surface
#   ✅ TacticalOverlay    — hull, liens, ligne défensive
#   ✅ EventLogger        — log unifié de tous les events
#   ✅ MatchStats         — stats finales par joueur
#   ✅ JSON final enrichi — toutes métriques exportées
# =============================================================================

import cv2
import time
import ws_bridge
import os
import numpy as np
import pandas as pd
import json
from collections import deque, defaultdict
from ultralytics import YOLO
from config import *

from auto_calibration_yolo import create_calibration_from_yolo, HomographySmoother
from team_classifier import TeamClassifier, SPECIAL, UNKNOWN, TEAM_A, TEAM_B
from db_manager import DBManager
from ocr import JerseyOCR, OCR_AVAILABLE
from pitch_visualizer import show_resized

# ── Modules tactiques ──────────────────────────────────────
from tactical_overlay import (
    PassDetector, ShotDetector, TacticalOverlay,
    TeamCompactness, draw_pass_network_on_minimap, export_shot_map,
)
from advanced_tactics import (
    FormationEstimator, ZoneAnalyzer, DuelDetector,
    EventLogger, MatchStats,
)
from xg_pressing import (
    CrossDetector, xGCalculator, PressingAnalyzer, LineDistanceAnalyzer,
)

from homography import (
    image_to_field,
    PlayerTracker,
    FIELD_W as FW,
    FIELD_H as FH,
    BOX_DEPTH,
    PENALTY_AREA_WIDTH,
)

try:
    from soccernet_calib import is_soccernet_available, SoccerNetCalibrator
    _SN_RECALIB = is_soccernet_available()
except ImportError:
    _SN_RECALIB = False


# =============================================================================
# KALMAN FILTER BALLON
# =============================================================================

class BallKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix   = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix    = np.array([[1,0,1,0],[0,1,0,1],
                                                [0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        self.kf.errorCovPost        = np.eye(4, dtype=np.float32)
        self._initialized = False
        self._lost        = 0
        self.MAX_LOST     = 20

    def update(self, x, y):
        m = np.array([[np.float32(x)], [np.float32(y)]])
        if not self._initialized:
            self.kf.statePost = np.array([x,y,0,0], np.float32).reshape(4,1)
            self._initialized = True
        self.kf.correct(m)
        self._lost = 0
        p = self.kf.predict()
        return float(p[0]), float(p[1])

    def predict(self):
        if not self._initialized: return None
        self._lost += 1
        if self._lost > self.MAX_LOST: return None
        p = self.kf.predict()
        return float(p[0]), float(p[1])

    def is_valid(self):
        return self._initialized and self._lost <= self.MAX_LOST


# =============================================================================
# SPRINT DETECTOR
# =============================================================================

class SprintDetector:
    SPRINT_KMH = 25.0
    MIN_FRAMES = 5

    def __init__(self):
        self.sprint_count = 0
        self._streak      = 0

    def update(self, speed_kmh):
        if speed_kmh >= self.SPRINT_KMH:
            self._streak += 1
            if self._streak == self.MIN_FRAMES:
                self.sprint_count += 1
        else:
            self._streak = 0


# =============================================================================
# HELPERS
# =============================================================================

def resolve_team_label(team_raw, xg, yg):
    if team_raw not in (UNKNOWN, SPECIAL):
        return team_raw
    if team_raw == SPECIAL:
        return "goalkeeper" if (xg < 10 or xg > FW - 10) else "referee"
    return TEAM_A if xg < FW / 2 else TEAM_B


def local_to_global(xm, ym, calibration_type):
    y_offset = (FH - PENALTY_AREA_WIDTH) / 2
    if calibration_type == 2:   return float(xm), float(ym + y_offset)
    elif calibration_type == 3: return float((FW - BOX_DEPTH) + xm), float(ym + y_offset)
    else:                       return float(xm), float(ym)


def get_zone(xg, team):
    t = FW / 3
    if team == TEAM_A:
        return "defense" if xg < t else ("mid" if xg < 2*t else "attack")
    elif team == TEAM_B:
        return "defense" if xg > 2*t else ("mid" if xg > t else "attack")
    return "unknown"


def export_heatmap(heatmap, path, width, height):
    if heatmap.max() == 0: return
    hm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    bg = np.full((height, width, 3), (34, 139, 34), dtype=np.uint8)
    out = cv2.addWeighted(bg, 0.3, hm, 0.7, 0)
    cv2.imwrite(path, out)
    print(f"[HEATMAP] → {path}")


# =============================================================================
# MINIMAP 2D
# =============================================================================

def draw_minimap_global(frame, tracked_players, ball_pos_global,
                        possession_team=None,
                        pass_network=None, player_last_pos=None,
                        minimap_w=300, minimap_h=195):

    mm = np.zeros((minimap_h, minimap_w, 3), dtype=np.uint8)
    n_bands = 14
    bw = minimap_w // n_bands
    for i in range(n_bands):
        col = (34, 120, 54) if i % 2 == 0 else (40, 140, 62)
        cv2.rectangle(mm, (i*bw, 0), ((i+1)*bw, minimap_h), col, -1)

    def m2p(xm, ym):
        px = int(np.clip(xm / FW * minimap_w, 0, minimap_w - 1))
        py = int(np.clip(ym / FH * minimap_h, 0, minimap_h - 1))
        return px, py

    lc, lw = (255, 255, 255), 1
    cv2.rectangle(mm, (0, 0), (minimap_w-1, minimap_h-1), lc, lw)
    mx = minimap_w // 2
    cv2.line(mm, (mx, 0), (mx, minimap_h), lc, lw)
    cv2.circle(mm, (mx, minimap_h//2), int(9.15/FW*minimap_w), lc, lw)
    cv2.circle(mm, (mx, minimap_h//2), 2, lc, -1)

    for x0, x1b, y0, y1b in [
        (0, BOX_DEPTH, (FH-PENALTY_AREA_WIDTH)/2, (FH+PENALTY_AREA_WIDTH)/2),
        (0, 5.5, (FH-18.32)/2, (FH+18.32)/2),
        (FW-BOX_DEPTH, FW, (FH-PENALTY_AREA_WIDTH)/2, (FH+PENALTY_AREA_WIDTH)/2),
        (FW-5.5, FW, (FH-18.32)/2, (FH+18.32)/2),
    ]:
        cv2.rectangle(mm, m2p(x0, y0), m2p(x1b, y1b), lc, lw)

    for xpen, ypen in [(11, FH/2), (FW-11, FH/2)]:
        cv2.circle(mm, m2p(xpen, ypen), 2, lc, -1)

    if pass_network and player_last_pos:
        draw_pass_network_on_minimap(mm, pass_network, player_last_pos,
                                     minimap_w, minimap_h)

    for p in tracked_players:
        fp = p.get("field_pos_global") or p.get("field_pos")
        if fp is None: continue
        xg, yg = fp
        if not (-5 <= xg <= FW+5 and -5 <= yg <= FH+5): continue
        px, py = m2p(xg, yg)
        color = p.get("team_color", (200, 200, 200))
        cv2.circle(mm, (px, py), 4, color, -1)
        cv2.circle(mm, (px, py), 4, (0, 0, 0), 1)
        if p.get("has_ball"):
            cv2.circle(mm, (px, py), 7, (0, 255, 255), 1)

    if ball_pos_global is not None:
        bx, by = ball_pos_global
        if 0 <= bx <= FW and 0 <= by <= FH:
            bpx, bpy = m2p(bx, by)
            cv2.circle(mm, (bpx, bpy), 5, (255, 255, 255), -1)
            cv2.circle(mm, (bpx, bpy), 5, (0, 0, 0), 1)

    fh, fw = frame.shape[:2]
    x_off = fw - minimap_w - 10
    y_off = fh - minimap_h - 10
    cv2.rectangle(frame,
                  (x_off-2, y_off-18),
                  (x_off+minimap_w+2, y_off+minimap_h+2),
                  (255, 255, 255), 2)
    poss = f"Poss: {possession_team or '?'}"
    cv2.putText(frame, poss, (x_off, y_off-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    frame[y_off:y_off+minimap_h, x_off:x_off+minimap_w] = mm
    return frame


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("VIDEO UTILISEE :", VIDEO_PATH)
    print("=" * 60)

    # ── Calibration initiale ──────────────────────────────────
    calib = create_calibration_from_yolo(
        video_path=VIDEO_PATH,
        model_path="runs/detect/train/weights/best.pt",
        json_path="calibration.json", conf=0.05,
    )
    H = np.array(calib["homography"], dtype=np.float64)
    calibration_type = calib["calibration_type"]
    smoother = HomographySmoother(alpha=0.15)
    smoother.update(H)
    RECALIB_EVERY = 300

    _sn_calibrator = None
    if _SN_RECALIB:
        try:
            _sn_calibrator = SoccerNetCalibrator()
            print("[main] SoccerNetCalibrator ✓")
        except Exception as e:
            print(f"[main] SoccerNetCalibrator non dispo : {e}")

    model = YOLO("yolov8x.pt")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Vidéo introuvable : {VIDEO_PATH}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    INFER_W = 640; INFER_H = 384
    scale_x = width / INFER_W
    scale_y = height / INFER_H
    SKIP_FRAMES  = 2
    TARGET_DELAY = 1.0 / fps
    EFF_FPS      = fps / SKIP_FRAMES

    writer = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    calib_f = max(CALIB_FRAMES_MIN, min(CALIB_FRAMES_MAX,
                  int(total * CALIB_FRAMES_RATIO)))

    # ── Instanciation de TOUS les modules ────────────────────
    team_clf   = TeamClassifier(calibration_frames=calib_f, outlier_sigma=3.5)
    jersey_ocr = JerseyOCR(enabled=OCR_AVAILABLE)
    db         = DBManager()
    db.create_match(MATCH_ID, TEAM_HOME, TEAM_AWAY, COMPETITION, VIDEO_PATH, fps, total)

    ball_kalman = BallKalman()

    # Events
    pass_detector  = PassDetector()
    shot_detector  = ShotDetector(eff_fps=EFF_FPS)
    cross_detector = CrossDetector(eff_fps=EFF_FPS)
    xg_calc        = xGCalculator()
    event_logger   = EventLogger()

    # Tactique
    tact_overlay    = TacticalOverlay()
    compactness     = TeamCompactness()
    formation_est   = FormationEstimator(smoothing=60)
    zone_analyzer   = ZoneAnalyzer()
    duel_detector   = DuelDetector()
    pressing        = PressingAnalyzer()
    line_distance   = LineDistanceAnalyzer()
    match_stats     = MatchStats()

    cv2.namedWindow("Tracking v8", cv2.WINDOW_NORMAL)
    ws_bridge.start()

    trackers  : dict = {}
    sprinters : dict = {}
    data      : list = []
    db_buffer : list = []
    all_events: list = []

    heatmap_a = np.zeros((height, width), dtype=np.float32)
    heatmap_b = np.zeros((height, width), dtype=np.float32)

    poss_frames = {TEAM_A: 0, TEAM_B: 0, "unknown": 0}

    frame_idx  = 0
    prev_frame = None

    POSS_WINDOW      = 10
    poss_window_hist : deque = deque(maxlen=POSS_WINDOW)
    player_last_pos  : dict  = {}

    # Formations courantes (affichage)
    formation_a = "?"
    formation_b = "?"

    while cap.isOpened():
        t0 = time.perf_counter()

        for _ in range(SKIP_FRAMES - 1):
            ret, _ = cap.read()
            frame_idx += 1
            if not ret: break

        ret, frame = cap.read()
        if not ret: break

        # ── Recalibration ──────────────────────────────────────
        if frame_idx > 0 and frame_idx % RECALIB_EVERY == 0:
            if prev_frame is not None:
                ph = cv2.calcHist([prev_frame], [0,1,2], None, [8,8,8], [0,256]*3)
                ch = cv2.calcHist([frame],      [0,1,2], None, [8,8,8], [0,256]*3)
                if cv2.compareHist(ph, ch, cv2.HISTCMP_CORREL) < 0.7:
                    smoother.reset()
            H_new = None
            if _sn_calibrator is not None:
                try:
                    H_sn, valid_sn, err_sn = _sn_calibrator.calibrate_frame(frame)
                    if H_sn is not None and valid_sn and err_sn < 3.0:
                        H_new = H_sn
                except Exception: pass
            if H_new is None:
                try:
                    nc = create_calibration_from_yolo(
                        video_path=VIDEO_PATH,
                        model_path="runs/detect/train/weights/best.pt",
                        json_path="calibration_live.json",
                        conf=0.05, max_frames=5, allow_manual_fallback=False,
                    )
                    H_new = np.array(nc["homography"], dtype=np.float64)
                    calibration_type = nc["calibration_type"]
                except Exception: pass
            H = smoother.update(H_new) if H_new is not None else smoother.current

        prev_frame = frame.copy()

        small_frame      = cv2.resize(frame, (INFER_W, INFER_H),
                                      interpolation=cv2.INTER_LINEAR)
        tracked_for_mm   = []
        tracked_for_3d   = []
        players_for_pass : dict  = {}
        players_for_duel : list  = []

        # ── Ballon + Kalman ──────────────────────────────────
        ball_pos_3d   = None
        ball_detected = False
        ball_results  = model(small_frame, classes=[32], conf=0.15, verbose=False)[0]

        if ball_results.boxes is not None and len(ball_results.boxes) > 0:
            b   = ball_results.boxes.xyxy[0].cpu().numpy()
            bx1 = int(b[0]*scale_x); bx2 = int(b[2]*scale_x)
            by2 = int(b[3]*scale_y)
            bpx = ((bx1+bx2)/2, by2)
            bf  = image_to_field(bpx, H,
                                 calibration_type=calibration_type, strict=False)
            if bf:
                xg_b, yg_b = local_to_global(bf[0], bf[1], calibration_type)
                xg_b, yg_b = ball_kalman.update(xg_b, yg_b)
                ball_pos_3d   = (xg_b, yg_b)
                ball_detected = True
            cv2.circle(frame, (int(bpx[0]), int(bpx[1])), 6, (0, 255, 255), -1)

        if not ball_detected:
            ball_pos_3d = ball_kalman.predict()

        # ── Tracking joueurs ──────────────────────────────────
        results = model.track(small_frame, persist=True, classes=[0],
                              tracker="botsort.yaml", conf=CONF, iou=IOU,
                              verbose=False)[0]

        if results.boxes is not None and results.boxes.id is not None:
            boxes     = results.boxes.xyxy.cpu().numpy()
            boxes[:, [0,2]] *= scale_x
            boxes[:, [1,3]] *= scale_y
            track_ids = results.boxes.id.int().cpu().tolist()

            for box, tid in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1+x2)/2, y2

                fp = image_to_field((cx, cy), H,
                                    calibration_type=calibration_type, strict=False)
                if not fp: continue
                xm, ym = fp
                xg, yg = local_to_global(xm, ym, calibration_type)

                team_raw = team_clf.update(frame, tid, x1, y1, x2, y2)
                team     = resolve_team_label(team_raw, xg, yg)
                t_color  = team_clf.get_box_color(tid)
                jersey   = jersey_ocr.update(frame, tid, x1, y1, x2, y2, frame_idx)

                if tid not in trackers:
                    trackers[tid]  = PlayerTracker(tid, EFF_FPS)
                    sprinters[tid] = SprintDetector()

                raw_spd = trackers[tid].update((xm, ym))
                if not hasattr(trackers[tid], "_spd_buf"):
                    trackers[tid]._spd_buf = deque(maxlen=5)
                if raw_spd is not None and raw_spd > 0:
                    trackers[tid]._spd_buf.append(raw_spd)
                buf   = list(trackers[tid]._spd_buf)
                speed = float(np.median(buf)) if buf else 0.0

                sprinters[tid].update(speed)

                ball_d   = (np.hypot(xg - ball_pos_3d[0], yg - ball_pos_3d[1])
                            if ball_pos_3d else float("inf"))
                has_ball = ball_d < 2.0

                xg_c = float(np.clip(xg, 0, FW))
                yg_c = float(np.clip(yg, 0, FH))
                zone  = get_zone(xg, team)

                player_last_pos[tid] = (xg_c, yg_c)

                # Garde-fou : seulement si classification stabilisée
                if team in (TEAM_A, TEAM_B) and team_clf.is_calibrated():
                    players_for_pass[tid] = {
                        "team"            : team,
                        "field_pos_global": (xg_c, yg_c),
                    }

                p_dict = {
                    "id"               : tid,
                    "team"             : team,
                    "foot_point"       : (int(cx), int(cy)),
                    "field_pos"        : (xm, ym),
                    "field_pos_global" : (xg_c, yg_c),
                    "team_color"       : t_color,
                    "speed"            : speed,
                    "has_ball"         : has_ball,
                    "zone"             : zone,
                }
                tracked_for_mm.append(p_dict)
                tracked_for_3d.append({
                    "id"        : jersey or tid,
                    "field_pos" : (xg, yg),
                    "team_color": t_color,
                    "speed"     : speed,
                    "has_ball"  : has_ball,
                })

                # Pour DuelDetector
                if team in (TEAM_A, TEAM_B):
                    players_for_duel.append({
                        "id"               : tid,
                        "team"             : team,
                        "field_pos_global" : (xg_c, yg_c),
                        "speed"            : speed,
                    })

                # Heatmaps
                hx = max(0, min(int(cx), width-1))
                hy = max(0, min(int(cy), height-1))
                if team == TEAM_A:
                    cv2.circle(heatmap_a, (hx, hy), 12, 1.0, -1)
                elif team == TEAM_B:
                    cv2.circle(heatmap_b, (hx, hy), 12, 1.0, -1)

                dist    = trackers[tid].distance
                is_warm = trackers[tid].frame_count <= trackers[tid].FRAMES_WARMUP

                row = {
                    "frame"        : frame_idx,
                    "track_id"     : tid,
                    "x_px"         : int(cx),
                    "y_px"         : int(cy),
                    "x_m"          : round(xg, 2),
                    "y_m"          : round(yg, 2),
                    "speed_kmh"    : round(speed, 2),
                    "distance_m"   : round(dist, 2),
                    "is_warmup"    : is_warm,
                    "team"         : team,
                    "jersey_number": jersey,
                    "zone"         : zone,
                    "sprint_count" : sprinters[tid].sprint_count,
                }
                data.append(row)
                match_stats.update_from_row({**row, "has_ball": int(has_ball)})

                db_buffer.append({
                    **row, "match_id"      : MATCH_ID,
                    "player_id"            : f"{team}_{jersey}" if jersey else None,
                    "ball_distance_m"      : round(ball_d, 2) if ball_d != float("inf") else None,
                    "has_ball"             : int(has_ball),
                })

                # Affichage
                cv2.rectangle(frame, (x1, y1), (x2, y2), t_color, 2)
                if team in ("goalkeeper", "referee"):
                    cv2.rectangle(frame, (x1-3, y1-3), (x2+3, y2+3), (0, 140, 255), 1)
                tag = {"team_a": "A", "team_b": "B",
                       "goalkeeper": "GK", "referee": "REF"}.get(team, "?")
                cv2.putText(frame, f"[{tag}]#{jersey or tid}",
                            (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, t_color, 2)
                if not is_warm:
                    sc = (0, 255, 0) if speed < 25 else (0, 0, 255)
                    cv2.putText(frame, f"{speed:.1f}km/h",
                                (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sc, 2)

        # ── ZoneAnalyzer ──────────────────────────────────────
        zone_analyzer.update(tracked_for_mm)

        # ── FormationEstimator ────────────────────────────────
        # Calculé toutes les 30 frames pour économiser CPU
        if frame_idx % 30 == 0:
            for team_lbl, form_attr in [(TEAM_A, "a"), (TEAM_B, "b")]:
                pts = [p["field_pos_global"]
                       for p in tracked_for_mm if p["team"] == team_lbl]
                if len(pts) >= 7:
                    form = formation_est.estimate(pts, team_lbl)
                    if form_attr == "a":
                        formation_a = form
                    else:
                        formation_b = form

        frame = formation_est.draw_formation_label(frame, formation_a, formation_b)

        # ── Possession lissée ─────────────────────────────────
        closest_tid, closest_dist, closest_team = None, float("inf"), None
        if ball_pos_3d:
            for tid, info in players_for_pass.items():
                px, py = info["field_pos_global"]
                d = np.hypot(px - ball_pos_3d[0], py - ball_pos_3d[1])
                if d < closest_dist:
                    closest_dist, closest_tid, closest_team = d, tid, info["team"]

        frame_team = closest_team if closest_dist < 2.0 else None
        poss_window_hist.append(frame_team)
        votes = defaultdict(int)
        for t in poss_window_hist:
            if t: votes[t] += 1
        current_poss_team = max(votes, key=votes.get) if votes else None
        current_poss_tid  = closest_tid

        poss_frames[current_poss_team if current_poss_team else "unknown"] += 1

        if current_poss_team and ball_pos_3d:
            db.insert_ball_event(MATCH_ID, frame_idx,
                                 ball_pos_3d[0], ball_pos_3d[1], 0.0,
                                 current_poss_tid, current_poss_team)

        # ── PressingAnalyzer ──────────────────────────────────
        pressing.update(tracked_for_mm, current_poss_team)

        # ── LineDistanceAnalyzer ──────────────────────────────
        for team_lbl in (TEAM_A, TEAM_B):
            pts = [p["field_pos_global"]
                   for p in tracked_for_mm if p["team"] == team_lbl]
            if pts:
                line_distance.update(pts, team_lbl)

        # ── CompactnessAnalyzer ───────────────────────────────
        compactness_data = {}
        for team_lbl, team_key in [(TEAM_A, "A"), (TEAM_B, "B")]:
            pts = [p["field_pos_global"]
                   for p in tracked_for_mm if p["team"] == team_lbl]
            if len(pts) >= 3:
                cmp = compactness.compute(pts)
                compactness_data[team_lbl] = cmp
                cv2.putText(frame,
                            f"Team{team_key} W={cmp['width']:.0f}m D={cmp['depth']:.0f}m",
                            (20, height-40 if team_lbl == TEAM_A else height-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # ── DuelDetector ──────────────────────────────────────
        duel_events = duel_detector.update(players_for_duel, frame_idx)
        for duel_ev in duel_events:
            all_events.append(duel_ev)
            event_logger.log(duel_ev)
        frame = duel_detector.draw_duels(frame, tracked_for_mm)

        # ── PassDetector ──────────────────────────────────────
        pass_ev = pass_detector.update(ball_pos_3d, players_for_pass, frame_idx)
        if pass_ev:
            all_events.append(pass_ev)
            event_logger.log(pass_ev)
            label = "PASS" if pass_ev["type"] == "pass" else "INTERCEPT"
            col   = (0, 255, 0) if pass_ev["type"] == "pass" else (0, 0, 255)
            cv2.putText(frame, f"{label} [{pass_ev.get('team','?')}]",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

        # ── ShotDetector + xG ─────────────────────────────────
        shot_ev = shot_detector.update(ball_pos_3d, current_poss_team,
                                       current_poss_tid, frame_idx)
        if shot_ev:
            # Enrichir avec xG avant de logger
            shot_ev = xg_calc.add_shot(shot_ev)
            all_events.append(shot_ev)
            event_logger.log(shot_ev)
            on_t = "ON TARGET" if shot_ev.get("on_target") else "OFF TARGET"
            cv2.putText(frame,
                        f"SHOT {on_t} [{shot_ev.get('team','?')}]"
                        f" xG={shot_ev.get('xg', 0):.2f}",
                        (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        # ── CrossDetector ─────────────────────────────────────
        cross_ev = cross_detector.update(ball_pos_3d, current_poss_team,
                                         current_poss_tid, frame_idx)
        if cross_ev:
            all_events.append(cross_ev)
            event_logger.log(cross_ev)
            cv2.putText(frame, f"CROSS [{cross_ev.get('team','?')}]",
                        (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)

        # ── TacticalOverlay ───────────────────────────────────
        frame = tact_overlay.draw(
            frame, tracked_for_mm,
            draw_links    = True,
            draw_hull     = True,
            draw_def_line = True,
            draw_triangles= False,
            draw_voronoi  = False,
        )

        if len(db_buffer) >= 500:
            db.insert_frame_batch(db_buffer)
            db_buffer.clear()

        team_clf.end_frame()

        frame = draw_minimap_global(
            frame, tracked_for_mm, ball_pos_3d,
            possession_team=current_poss_team,
            pass_network=pass_detector.pass_network,
            player_last_pos=player_last_pos,
        )

        ws_bridge.send(tracked_for_3d, ball_pos_3d, frame_idx)
        writer.write(frame)
        show_resized("Tracking v8", frame, 1200, 700)

        # Console
        total_pf = sum(poss_frames.values()) or 1
        pct_a    = 100 * poss_frames[TEAM_A]    / total_pf
        pct_b    = 100 * poss_frames[TEAM_B]    / total_pf
        pct_unk  = 100 * poss_frames["unknown"] / total_pf
        elapsed  = time.perf_counter() - t0
        print(
            f"\rFrame {frame_idx:>5}/{total} | {elapsed*1000:.0f}ms"
            f" | balle={'OK' if ball_pos_3d else 'lost'}"
            f" | Poss A={pct_a:.0f}% B={pct_b:.0f}%"
            f" | Form A={formation_a} B={formation_b}"
            f" | Pass A={pass_detector.pass_count.get(TEAM_A,0)}"
            f" B={pass_detector.pass_count.get(TEAM_B,0)}"
            f" | Shots={len(shot_detector.shots)}"
            f" | xG A={xg_calc.summary()['xg_team_a']}"
            f" B={xg_calc.summary()['xg_team_b']}"
            f" | Crosses={len(cross_detector.crosses)}"
            f" | calib={'✓' if team_clf.is_calibrated() else '…'}",
            end=""
        )
        wait_ms = max(1, int(((TARGET_DELAY * SKIP_FRAMES) - elapsed) * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord("q"): break
        frame_idx += 1

    print()

    # ── Finalisation ──────────────────────────────────────────
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    if db_buffer:
        db.insert_frame_batch(db_buffer)

    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_CSV, index=False)

    os.makedirs(REPORT_DIR, exist_ok=True)

    export_heatmap(heatmap_a, os.path.join(REPORT_DIR, "heatmap_team_a.png"), width, height)
    export_heatmap(heatmap_b, os.path.join(REPORT_DIR, "heatmap_team_b.png"), width, height)

    if shot_detector.shots:
        export_shot_map(shot_detector.shots, os.path.join(REPORT_DIR, "shot_map.png"))

    if all_events:
        pd.DataFrame(all_events).to_csv(
            os.path.join(REPORT_DIR, "events.csv"), index=False)
        print(f"[EVENTS] {len(all_events)} événements exportés.")

    match_stats.update_from_events(all_events)

    # ── Résumé console ────────────────────────────────────────
    total_pf = sum(poss_frames.values()) or 1
    print("\n── RÉSUMÉ FINAL ────────────────────────────────────────")
    print("POSSESSION :")
    for k, v in poss_frames.items():
        print(f"  {k:12s} : {v:5d} frames ({100*v/total_pf:.1f}%)")
    print("\nPASSES    :", pass_detector.summary())
    print("TIRS      :", shot_detector.summary())
    print("CENTRES   :", cross_detector.summary())
    print("xG        :", {k: v for k, v in xg_calc.summary().items()
                          if k != "xg_per_shot"})
    print("PRESSING  :", pressing.summary())
    print("INTERLIGNES:", line_distance.summary())
    print("DUELS     :", duel_detector.summary())
    print("ZONES A   :", zone_analyzer.get_occupation(TEAM_A))
    print("ZONES B   :", zone_analyzer.get_occupation(TEAM_B))
    print("EVENTS    :", event_logger.summary())
    match_stats.print_top_players(5)
    print("────────────────────────────────────────────────────────")

    # ── JSON FINAL ENRICHI ────────────────────────────────────
    db.finalize_match(MATCH_ID, fps)

    json_path = os.path.join(REPORT_DIR, f"rapport_{MATCH_ID}.json")
    db.export_match_json(MATCH_ID, json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    total_pf = sum(poss_frames.values()) or 1
    report["possession"] = {
        "team_a_pct"  : round(100 * poss_frames[TEAM_A]    / total_pf, 1),
        "team_b_pct"  : round(100 * poss_frames[TEAM_B]    / total_pf, 1),
        "unknown_pct" : round(100 * poss_frames["unknown"] / total_pf, 1),
    }
    report["passes"]      = pass_detector.summary()
    report["shots"]       = shot_detector.summary()
    report["crosses"]     = cross_detector.summary()
    report["xg"]          = xg_calc.summary()
    report["pressing"]    = pressing.summary()
    report["line_distance"] = line_distance.summary()
    report["duels"]       = duel_detector.summary()
    report["zones"]       = zone_analyzer.summary()
    report["formations"]  = {
        "team_a": formation_a,
        "team_b": formation_b,
    }
    report["compactness"] = {
        k: v for k, v in compactness_data.items()
    }
    report["events"] = {
        "all"    : all_events,
        "summary": event_logger.summary(),
    }
    report["player_stats"] = match_stats.to_dict()

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[JSON] Rapport complet exporté → {json_path}")

    db.close()


if __name__ == "__main__":
    main()