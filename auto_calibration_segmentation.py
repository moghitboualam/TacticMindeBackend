"""
=============================================================================
AUTO CALIBRATION SEGMENTATION — Pipeline Direct
=============================================================================
L'IA détecte les keypoints → coordonnées pixel → homographie → minimap.
Pas de dictionnaire manuel. Le modèle Roboflow retourne des class_name
(1-13) qui correspondent directement aux points FIFA du terrain.
On teste 4 orientations automatiquement (normal, miroir X, miroir Y, XY).
=============================================================================
"""

import cv2
import os
import json
import numpy as np
from datetime import datetime
from inference import get_model
from homography import load_calibration, save_calibration, interactive_homography_calibration

FIELD_W = 105.0
FIELD_H = 68.0

# Coordonnées terrain FIFA pour chaque class_name Roboflow
ROBOFLOW_KEYPOINTS = {
    1:  (0.0,   0.0),
    2:  (105.0, 0.0),
    3:  (0.0,   68.0),
    4:  (105.0, 68.0),
    5:  (52.5,  0.0),
    6:  (52.5,  68.0),
    7:  (52.5,  34.0),
    8:  (11.0,  34.0),
    9:  (94.0,  34.0),
    10: (16.5,  13.84),
    11: (16.5,  54.16),
    12: (88.5,  13.84),
    13: (88.5,  54.16),
}

try:
    print("[CALIB] Chargement modèle Roboflow...")
    model_pitch = get_model(
        model_id="football-field-detection-f07vi/15",
        api_key="aDS4Fq5tnDOY4ZQvzIsx"
    )
    print("[CALIB] ✔ Modèle chargé.")
except Exception as e:
    print(f"[CALIB] ❌ Erreur : {e}")
    model_pitch = None


def get_frame(video_path, frame_id=30):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Impossible de lire la frame {frame_id}")
    return frame


def extract_keypoints(predictions, min_conf=0.4):
    img_pts, field_pts, ids = [], [], []
    for obj in predictions:
        if not (hasattr(obj, "keypoints") and obj.keypoints):
            continue
        for kp in obj.keypoints:
            conf = getattr(kp, "confidence", 1.0)
            if conf < min_conf:
                continue
            class_name = getattr(kp, "class_name", getattr(kp, "name", None))
            if class_name is None:
                continue
            try:
                pid = int(str(class_name))
            except ValueError:
                continue
            if pid not in ROBOFLOW_KEYPOINTS:
                continue
            img_pts.append([kp.x, kp.y])
            field_pts.append(list(ROBOFLOW_KEYPOINTS[pid]))
            ids.append(pid)
    return np.float32(img_pts), np.float32(field_pts), ids


def _evaluate_H(H, img_pts, field_pts, mask):
    mask_bool = mask.ravel().astype(bool)
    errors = []
    for ip, fp, ok in zip(img_pts, field_pts, mask_bool):
        if not ok:
            continue
        p = H @ np.array([ip[0], ip[1], 1.0])
        if abs(p[2]) < 1e-8:
            continue
        p /= p[2]
        errors.append(np.linalg.norm(p[:2] - fp))
    err  = float(np.mean(errors)) if errors else 999.0
    _, sv, _ = np.linalg.svd(H)
    cond = sv[0] / sv[-1] if sv[-1] > 1e-8 else 999999.0
    return err, cond, mask_bool


def compute_homography_direct(img_pts, field_pts, ids):
    """
    Essaie 4 orientations du terrain et retourne la meilleure homographie.
    """
    if len(img_pts) < 4:
        print(f"[CALIB] ❌ Seulement {len(img_pts)} points (minimum 4)")
        return None, None, 999.0

    # 4 orientations possibles du terrain
    orientations = {
        "direct":   field_pts.copy(),
        "miroir_X": field_pts.copy() * np.float32([-1, 1]) + np.float32([FIELD_W, 0]),
        "miroir_Y": field_pts.copy() * np.float32([1, -1]) + np.float32([0, FIELD_H]),
        "miroir_XY": field_pts.copy() * np.float32([-1, -1]) + np.float32([FIELD_W, FIELD_H]),
    }

    best_err  = 999.0
    best_H    = None
    best_fp   = None

    for name, fp in orientations.items():
        H, mask = cv2.findHomography(img_pts, fp, cv2.RANSAC, 8.0)
        if H is None:
            continue
        err, cond, mask_bool = _evaluate_H(H, img_pts, fp, mask)
        n_inliers = mask_bool.sum()
        inlier_ids = [ids[i] for i in range(len(ids)) if mask_bool[i]]
        print(f"[CALIB]   {name:<12} → erreur={err:.3f}m | cond={cond:.0f} | inliers={n_inliers} {inlier_ids}")

        if err < best_err and cond < 1e4 and n_inliers >= 4:
            best_err = err
            best_H   = H
            best_fp  = fp

    if best_H is not None:
        print(f"[CALIB] ✅ Meilleure homographie : erreur={best_err:.3f}m")
        return best_H, best_fp, best_err

    # Si aucune orientation ne passe le filtre, prendre la moins mauvaise
    print("[CALIB] ⚠ Aucune orientation parfaite, on prend la moins mauvaise...")
    for name, fp in orientations.items():
        H, mask = cv2.findHomography(img_pts, fp, cv2.RANSAC, 8.0)
        if H is None:
            continue
        err, cond, _ = _evaluate_H(H, img_pts, fp, mask)
        if err < best_err:
            best_err = err
            best_H   = H
            best_fp  = fp

    return best_H, best_fp, best_err


def load_or_create_calibration_segmentation(
    video_path,
    json_path="calibration.json",
    calibration_type=1,
    force_recalib=False,
):
    # ── 1. Calibration existante ──────────────────────────────────────────────
    if os.path.exists(json_path) and not force_recalib:
        data = load_calibration(json_path)
        if data is not None:
            print("[CALIB] ✔ Calibration chargée.")
            return data

    print("\n[CALIB] ══════════════════════════════════════════")
    print("[CALIB]  Calibration automatique directe Roboflow")
    print("[CALIB] ══════════════════════════════════════════")

    if model_pitch is None:
        raise RuntimeError("Modèle Roboflow non disponible.")

    # ── 2. Essai multi-frames ─────────────────────────────────────────────────
    CANDIDATE_FRAMES = [30, 60, 90, 150, 200]
    best_H, best_img, best_field, best_err = None, None, None, 999.0

    for fid in CANDIDATE_FRAMES:
        try:
            frame = get_frame(video_path, frame_id=fid)
        except RuntimeError as e:
            continue

        print(f"\n[CALIB] ── Frame {fid} ──────────────────────────────")

        try:
            results     = model_pitch.infer(frame)
            predictions = (results[0].predictions
                          if isinstance(results, list)
                          else results.predictions)
        except Exception as e:
            print(f"[CALIB] ❌ Inférence : {e}")
            continue

        if not predictions:
            print("[CALIB] Aucune détection.")
            continue

        img_pts, field_pts, ids = extract_keypoints(predictions, min_conf=0.4)

        print(f"[CALIB] {len(img_pts)} keypoints IA → terrain :")
        for pid, ip, fp in zip(ids, img_pts, field_pts):
            print(f"  ID {pid:2d} | px=({ip[0]:6.0f},{ip[1]:6.0f})"
                  f" → ({fp[0]:6.1f},{fp[1]:5.2f})m")

        if len(img_pts) < 4:
            print("[CALIB] Pas assez de points.")
            continue

        H, fp_used, err = compute_homography_direct(img_pts, field_pts, ids)

        if H is not None and err < best_err:
            best_err   = err
            best_H     = H
            best_img   = img_pts
            best_field = fp_used
            print(f"[CALIB] 🏆 Nouveau meilleur : erreur={err:.3f}m")

        if best_err < 1.5:
            print("[CALIB] Qualité excellente, arrêt.")
            break

    # ── 3. Sauvegarder ───────────────────────────────────────────────────────
    if best_H is not None:
        qualite = ("✅ Excellente" if best_err < 1.0
                   else "⚠ Acceptable" if best_err < 3.0
                   else "❌ Médiocre")

        result = {
            "calibration_type":   calibration_type,
            "type_nom":           "Roboflow Direct",
            "image_points":       best_img.tolist(),
            "field_points":       best_field.tolist(),
            "homography":         best_H.tolist(),
            "reprojection_error": best_err,
            "method":             "roboflow-direct",
            "date":               datetime.now().isoformat(),
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        result["homography"]   = np.array(result["homography"],   dtype=np.float64)
        result["image_points"] = np.float32(result["image_points"])
        result["field_points"] = np.float32(result["field_points"])

        print(f"\n[CALIB] ✔ Sauvegardé → {json_path}")
        print(f"[CALIB]   Qualité : {best_err:.3f}m {qualite}")
        return result

    # ── 4. Secours manuel ─────────────────────────────────────────────────────
    print("\n[CALIB] ⚠ Échec automatique → calibration manuelle")
    calib = interactive_homography_calibration(video_path)
    save_calibration(calib, json_path)
    return calib