import cv2
import os
import uuid
import numpy as np
import pandas as pd
from ultralytics import YOLO

from config import *

from team_classifier import TeamClassifier, SPECIAL, UNKNOWN, TEAM_A, TEAM_B
from db_manager import DBManager
from ocr import JerseyOCR, OCR_AVAILABLE
from pitch_visualizer import create_pitch, draw_player, draw_ball, show_resized
from possession import PossessionTracker
from reports import generate_reports

from homography import (
    load_or_create_calibration,
    image_to_field,
    draw_calibration_debug,
    BallStateTracker,
    draw_ball_status,
    draw_minimap,
    filter_ghost_tracks,
    PlayerTracker
)


# ============================================================
# MAIN
# ============================================================

def main():
    # ── ÉTAPE 1 : Calibration homographie interactive ─────────
    print("\n" + "█"*62)
    print("  SYSTÈME DE TRACKING FOOTBALL v4")
    print("█"*62)

    calib = load_or_create_calibration(VIDEO_PATH, "calibration.json")
    H = np.array(calib["homography"], dtype=np.float64)
    calibration_type = calib["calibration_type"]
    cap_debug = cv2.VideoCapture(VIDEO_PATH)
    ret_debug, frame_debug = cap_debug.read()
    cap_debug.release()

    if ret_debug:
        draw_calibration_debug(
            frame_debug,
            np.float32(calib["image_points"]),
            calibration_type,
            output_path=os.path.join(REPORT_DIR, "calibration_debug.png")
        )

    # ── ÉTAPE 2 : Init modèle et vidéo ───────────────────────
    model = YOLO(MODEL_NAME)
    cap   = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Vidéo introuvable : {VIDEO_PATH}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n[INFO] {width}×{height} @ {fps:.1f} fps — {total} frames")

    writer = cv2.VideoWriter(OUTPUT_VIDEO,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))


    calib_f = max(CALIB_FRAMES_MIN,
                  min(CALIB_FRAMES_MAX, int(total * CALIB_FRAMES_RATIO)))
    print(f"[INFO] Calibration équipes : {calib_f} frames ({calib_f/fps:.1f}s)")

    team_clf   = TeamClassifier(calibration_frames=calib_f, outlier_sigma=2.0)
    jersey_ocr = JerseyOCR(enabled=OCR_AVAILABLE)
    possession = PossessionTracker()
    db         = DBManager()

    db.create_match(MATCH_ID, TEAM_HOME, TEAM_AWAY, COMPETITION,
                    VIDEO_PATH, fps, total)
    if SQUAD_JSON and os.path.exists(SQUAD_JSON):
        db.load_squad(SQUAD_JSON)

    base_pitch = create_pitch(FIELD_LENGTH_M, FIELD_WIDTH_M, PITCH_SCALE)
    pitch_w, pitch_h = base_pitch.shape[1], base_pitch.shape[0]

    data      = []
    db_buffer = []
    heatmap   = np.zeros((height, width), dtype=np.float32)
    frame_idx = 0
    ball_pos  = None

    cv2.namedWindow("Tracking v4",       cv2.WINDOW_NORMAL)
    cv2.namedWindow("Tactical Board 2D", cv2.WINDOW_NORMAL)

    print(f"[INFO] Match ID : {MATCH_ID}")
    print("[...] Tracking démarré — appuyez sur 'q' pour quitter\n")
    
    trackers = {}

    ball_tracker = BallStateTracker(
        calibration_type=calibration_type
    )
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        pitch_frame  = base_pitch.copy()
        players_this = {}

       # Détection ballon séparée
        ball_results = model(frame, classes=[32], conf=0.15, verbose=False)[0]

        if ball_results.boxes is not None and len(ball_results.boxes) > 0:
            box = ball_results.boxes.xyxy[0].cpu().numpy()
            bx1, by1, bx2, by2 = map(int, box)

            ball_px = ((bx1 + bx2) / 2, by2)

            ball_field = image_to_field(
                ball_px,
                H,
                calibration_type=calibration_type,
                strict=False
            )

            if ball_field is not None:
                ball_pos = ball_field
                draw_ball(
                    pitch_frame,
                    ball_pos[0],
                    ball_pos[1],
                    PITCH_SCALE,
                    pitch_w,
                    pitch_h
                )

            cv2.circle(frame, (int(ball_px[0]), int(ball_px[1])), 6, (0, 255, 255), -1)

        # Tracking joueurs seulement
        results = model.track(
            frame,
            persist=True,
            classes=[0],
            tracker="botsort.yaml",
            conf=CONF,
            iou=IOU,
            verbose=False
        )[0]
        tracked_for_minimap = []

        if results.boxes is not None and results.boxes.id is not None:
            boxes     = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.int().cpu().tolist()
            cls_ids   = results.boxes.cls.int().cpu().tolist()
            

            for box, tid, cls_id in zip(boxes, track_ids, cls_ids):
                x1, y1, x2, y2 = map(int, box)

                cx = (x1 + x2) / 2
                cy = y2

                field_pos = image_to_field(
                    (cx, cy),
                    H,
                    calibration_type=calibration_type,
                    strict=False
                )

                if field_pos is None:
                    continue

                xm, ym = field_pos

                # ─────────────────────────────────────
                # BALLON
                # ─────────────────────────────────────
               

                # ─────────────────────────────────────
                # JOUEUR
                # ─────────────────────────────────────
                team = team_clf.update(frame, tid, x1, y1, x2, y2)

                t_color = team_clf.get_box_color(tid)

                tracked_for_minimap.append({
                    "id": tid,
                    "foot_point": (cx, cy),
                    "team_color": t_color
                })

                jersey = jersey_ocr.update(
                    frame,
                    tid,
                    x1,
                    y1,
                    x2,
                    y2,
                    frame_idx
                )

                player_id = f"{team}_{jersey}" if jersey else None

                if tid not in trackers:

                    trackers[tid] = PlayerTracker(
                        tid,
                        fps
                    )

                speed = trackers[tid].update((xm, ym))

                if speed is None:
                    continue

                dist = trackers[tid].distance

                is_warm = (
                    trackers[tid].frame_count
                    <= trackers[tid].FRAMES_WARMUP
                )

                if team not in ["special", "unknown"]:
                    players_this[tid] = (xm, ym, team)


                ball_d = (
                    np.hypot(
                        xm - ball_pos[0],
                        ym - ball_pos[1]
                    )
                    if ball_pos else float("inf")
                )

                has_ball = False

                # ─────────────────────────────────────
                # HEATMAP
                # ─────────────────────────────────────
                hx = max(0, min(int(cx), width - 1))
                hy = max(0, min(int(cy), height - 1))

                cv2.circle(
                    heatmap,
                    (hx, hy),
                    12,
                    1.0,
                    -1
                )

                # ─────────────────────────────────────
                # CSV / DB
                # ─────────────────────────────────────
                row = {
                    "frame": frame_idx,
                    "track_id": tid,
                    "x_px": int(cx),
                    "y_px": int(cy),
                    "x_m": round(xm, 2),
                    "y_m": round(ym, 2),
                    "speed_kmh": round(speed, 2),
                    "distance_m": round(dist, 2),
                    "is_warmup": is_warm,
                    "team": team,
                    "jersey_number": jersey,
                }

                data.append(row)

                db_buffer.append({
                    **row,
                    "match_id": MATCH_ID,
                    "player_id": player_id,
                    "ball_distance_m": (
                        round(ball_d, 2)
                        if ball_d != float("inf")
                        else None
                    ),
                    "has_ball": int(has_ball),
                })

                # ─────────────────────────────────────
                # DESSIN
                # ─────────────────────────────────────
                is_special = (team == SPECIAL)
                is_unknown = (team == UNKNOWN)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    t_color,
                    2
                )

                if is_special:
                    cv2.rectangle(
                        frame,
                        (x1 - 3, y1 - 3),
                        (x2 + 3, y2 + 3),
                        (0, 140, 255),
                        1
                    )

                tag = (
                    "?"
                    if is_unknown
                    else "GK/ARB"
                    if is_special
                    else "A"
                    if team == TEAM_A
                    else "B"
                )

                lbl = (
                    f"[{tag}]#{jersey}"
                    if jersey
                    else f"[{tag}]{tid}"
                )

                cv2.putText(
                    frame,
                    lbl,
                    (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    t_color,
                    2
                )

                if not is_warm:

                    sc = (
                        (0, 255, 0)
                        if speed < 25
                        else (0, 0, 255)
                    )

                    cv2.putText(
                        frame,
                        f"{speed:.1f}km/h",
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        sc,
                        2
                    )

                    cv2.putText(
                        frame,
                        f"{dist:.0f}m",
                        (x1, y2 + 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (200, 200, 200),
                        1
                    )

                    if has_ball:

                        cv2.putText(
                            frame,
                            "* BALLON",
                            (x1, y2 + 56),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 0),
                            2
                        )

                else:

                    cv2.putText(
                        frame,
                        "...",
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (180, 180, 180),
                        1
                    )

                pc = (
                    (0, 140, 255)
                    if is_special
                    else t_color
                )

                draw_player(
                    pitch_frame,
                    xm,
                    ym,
                    jersey or tid,
                    PITCH_SCALE,
                    pitch_w,
                    pitch_h,
                    speed,
                    pc,
                    has_ball
                )
                    

        # ── Possession ────────────────────────────────────────
        if ball_pos and players_this:
            nid, nteam, nd = possession.update(
                ball_pos[0], ball_pos[1], players_this)
            if tid == nid:
                has_ball = True
            if nteam:
                db.insert_ball_event(MATCH_ID, frame_idx,
                                     ball_pos[0], ball_pos[1],
                                     0.0, nid , nteam)

        # Flush DB
        if len(db_buffer) >= 500:
            db.insert_frame_batch(db_buffer)
            db_buffer.clear()

        # Overlay possession
        poss = possession.pct()
        if poss:
            y_off = 30
            for tname, pct in poss.items():
                tc = team_clf.get_team_colors().get(tname,(200,200,200))
                cv2.putText(frame, f"{tname}: {pct}%",
                            (10,y_off),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, tc, 2)
                y_off += 26

        # Légende équipes
        if team_clf.is_calibrated():
            tc = team_clf.get_team_colors()
            cv2.rectangle(frame, (width-175,5), (width-5,80),
                          (30,30,30), -1)
            cv2.putText(frame,"Equipe A",(width-165,25),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,
                        tc.get(TEAM_A,(255,80,20)),2)
            cv2.putText(frame,"Equipe B",(width-165,50),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,
                        tc.get(TEAM_B,(20,130,255)),2)
            cv2.putText(frame,"GK/Arb", (width-165,73),
                        cv2.FONT_HERSHEY_SIMPLEX,0.50,
                        (0,140,255),2)
        else:
            cv2.putText(frame,"Calibration...",
                        (10,height-20),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,
                        (0,200,255),2)

        team_clf.end_frame()
        frame = draw_minimap(frame, tracked_for_minimap, H, calibration_type)

        writer.write(frame)
        show_resized("Tracking v4", frame, 1200, 700)
        show_resized("Tactical Board 2D", pitch_frame, 900, 600)

        if frame_idx % 100 == 0:
            pct = (frame_idx/total*100) if total else 0
            print(f"  Frame {frame_idx:>5}/{total}  ({pct:.1f}%)", end="\r")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n[INFO] Arrêt manuel.")
            break

        frame_idx += 1

    cap.release(); writer.release(); cv2.destroyAllWindows()
    trackers = filter_ghost_tracks(
    trackers,
    min_frames=10,
    min_distance_m=1.0
    )
    if db_buffer:
        db.insert_frame_batch(db_buffer)

    print(f"\n[OK] {frame_idx} frames traitées.")

    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] CSV → {OUTPUT_CSV}")

    db.finalize_match(MATCH_ID, fps)
    json_path = db.export_match_json(
        MATCH_ID,
        os.path.join(REPORT_DIR, f"rapport_{MATCH_ID}.json"))
    db.close()

    generate_reports(df, heatmap, width, height,
                     REPORT_DIR, possession.pct())
    print(f"[OK] Rapports → {REPORT_DIR}/")
    print(f"[OK] JSON     → {json_path}")
    print("[DONE]")


if __name__ == "__main__":
    main()