"""
=============================================================================
SOCCERNET_CALIB.PY
=============================================================================
Encapsule le pipeline SoccerNet (sn-calibration) pour produire une
homographie compatible avec le reste du projet.

Utilisé UNIQUEMENT comme première tentative dans auto_calibration_yolo.py.
Si ce fichier est absent ou échoue → le projet continue normalement.

Prérequis :
  sn-calibration/ cloné dans le même dossier que ce fichier
  sn-calibration/resources/
      soccer_pitch_segmentation.pth
      mean.npy
      std.npy
=============================================================================
"""

import sys
import os
import cv2
import numpy as np
import json
from datetime import datetime

# ── Ajouter sn-calibration au path ──────────────────────────────────────────
_SN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "sn-calibration")
if os.path.isdir(_SN_DIR) and _SN_DIR not in sys.path:
    sys.path.insert(0, _SN_DIR)

FIELD_W = 105.0
FIELD_H = 68.0

# =============================================================================
# VÉRIFICATION DISPONIBILITÉ
# =============================================================================

def is_soccernet_available() -> bool:
    """
    Retourne True si sn-calibration est installé ET les poids présents.
    Appelé une seule fois au démarrage pour ne pas bloquer.
    """
    if not os.path.isdir(_SN_DIR):
        return False
    _res = os.path.join(_SN_DIR, "resources")
    for f in ["soccer_pitch_segmentation.pth", "mean.npy", "std.npy"]:
        if not os.path.exists(os.path.join(_res, f)):
            return False
    try:
        import torch  # noqa
        from src.detect_extremities import SegmentationNetwork  # noqa
        from src.baseline_cameras import (  # noqa
            estimate_homography_from_line_correspondences,
            normalization_transform,
        )
        from src.camera import Camera  # noqa
        from src.soccerpitch import SoccerPitch  # noqa
        return True
    except ImportError:
        return False


# =============================================================================
# CALIBRATEUR
# =============================================================================

class SoccerNetCalibrator:
    """
    Calibrateur basé sur SegmentationNetwork de sn-calibration.

    Pipeline par frame :
      1. SegmentationNetwork.analyse_image()    → masque 29 classes lignes
      2. generate_class_synthesis()             → cercles sur chaque ligne
      3. get_line_extremities()                 → extrémités normalisées
      4. estimate_homography_from_line_correspondences() → H depuis lignes
      5. Camera.from_homography() + refine_camera()      → H raffinée
    """

    # Résolution d'inférence du réseau (fixe, entraîné sur 640×360)
    _INFER_W = 640
    _INFER_H = 360

    def __init__(self, device: str = None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        _res = os.path.join(_SN_DIR, "resources")
        weights = os.path.join(_res, "soccer_pitch_segmentation.pth")
        mean_f  = os.path.join(_res, "mean.npy")
        std_f   = os.path.join(_res, "std.npy")

        from src.detect_extremities import (
            SegmentationNetwork,
            generate_class_synthesis,
            get_line_extremities,
        )
        from src.baseline_cameras import (
            estimate_homography_from_line_correspondences,
            normalization_transform,
        )
        from src.camera import Camera
        from src.soccerpitch import SoccerPitch

        # Stocker les fonctions importées
        self._gen_synthesis   = generate_class_synthesis
        self._get_extremities = get_line_extremities
        self._estimate_H      = estimate_homography_from_line_correspondences
        self._normalize       = normalization_transform
        self._Camera          = Camera
        self._field           = SoccerPitch()

        # Charger le réseau sur GPU si disponible
        self._net = SegmentationNetwork(
            weights, mean_f, std_f,
            num_classes=29,
            width=self._INFER_W,
            height=self._INFER_H,
        )
        # Forcer le modèle sur le device choisi
        import torch
        if self.device == "cuda" and torch.cuda.is_available():
            self._net.model = self._net.model.cuda()
            self._net.device = torch.device("cuda")

        print(f"[SN-CALIB] SegmentationNetwork chargé — device={self.device}")

    # ─────────────────────────────────────────────────────────────────────────
    # API PRINCIPALE
    # ─────────────────────────────────────────────────────────────────────────

    def calibrate_frame(self, frame_bgr: np.ndarray,
                        min_lines: int = 4) -> tuple:
        """
        Calcule H depuis un frame BGR.

        Retourne : (H, valid, error_m)
          H       : np.ndarray(3,3) float64 ou None
          valid   : bool
          error_m : float (inf si échec)
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None, False, float("inf")

        orig_h, orig_w = frame_bgr.shape[:2]

        # 1. Segmentation
        sem_mask = self._net.analyse_image(frame_bgr)

        # 2. Synthèse → cercles
        skeletons   = self._gen_synthesis(sem_mask, radius=6)
        extremities = self._get_extremities(
            skeletons,
            maxdist=40,
            width=self._INFER_W,
            height=self._INFER_H,
        )

        if len(extremities) < min_lines:
            return None, False, float("inf")

        # 3. Correspondances lignes 2D ↔ 3D
        line_matches    = []
        potential_3d_2d = {}
        src_pts         = []

        for line_name, pts in extremities.items():
            if line_name == "Circle central" or "unknown" in line_name:
                continue
            if line_name not in self._field.line_extremities_keys:
                continue

            p1 = np.array([
                pts[0]['x'] * self._INFER_W,
                pts[0]['y'] * self._INFER_H,
                1.0,
            ])
            p2 = np.array([
                pts[1]['x'] * self._INFER_W,
                pts[1]['y'] * self._INFER_H,
                1.0,
            ])
            src_pts.extend([p1, p2])

            P3D1 = self._field.line_extremities_keys[line_name][0]
            P3D2 = self._field.line_extremities_keys[line_name][1]
            for P3D, p in [(P3D1, p1), (P3D2, p2)]:
                potential_3d_2d.setdefault(P3D, []).append(p)

            line_2d    = np.cross(p1, p2)
            line_pitch = self._field.get_2d_homogeneous_line(line_name)
            if (line_pitch is not None
                    and not np.isnan(line_2d).any()
                    and not np.isinf(line_2d).any()):
                line_matches.append((line_pitch, line_2d))

        if len(line_matches) < min_lines:
            return None, False, float("inf")

        # 4. Homographie depuis les lignes
        target_pts = [self._field.point_dict[k][:2]
                      for k in potential_3d_2d.keys()]
        T1 = self._normalize(target_pts)
        T2 = self._normalize(src_pts)

        success, H_lines = self._estimate_H(line_matches, T1, T2)
        if not success:
            return None, False, float("inf")

        # 5. Raffiner avec Camera
        cam     = self._Camera(self._INFER_W, self._INFER_H)
        success = cam.from_homography(H_lines)

        if success:
            point_matches = []
            for k, candidates in potential_3d_2d.items():
                p3d       = self._field.point_dict[k]
                projected = cam.project_point(p3d)
                if 0 < projected[0] < self._INFER_W and \
                   0 < projected[1] < self._INFER_H:
                    dists    = [np.hypot(projected[0] - c[0],
                                        projected[1] - c[1])
                                for c in candidates]
                    best_idx = int(np.argmin(dists))
                    if dists[best_idx] < 100:
                        point_matches.append(
                            (p3d, candidates[best_idx][:2]))
            if len(point_matches) > 3:
                cam.refine_camera(point_matches)

        # 6. Remettre H à l'échelle de la résolution originale
        H_full, err, valid = self._H_to_fullres(
            cam if success else None,
            H_lines,
            orig_w, orig_h,
        )

        return H_full, valid, err

    # ─────────────────────────────────────────────────────────────────────────
    # INTERNE
    # ─────────────────────────────────────────────────────────────────────────

    def _H_to_fullres(self, cam, H_lines,
                      orig_w: int, orig_h: int) -> tuple:
        """Remet H à l'échelle de la résolution originale."""
        sx = orig_w / self._INFER_W
        sy = orig_h / self._INFER_H
        S  = np.diag([sx, sy, 1.0])

        if cam is not None:
            try:
                H_cam = cam.get_homography()
                if H_cam is not None:
                    H_full  = np.linalg.inv(S) @ H_cam @ S
                    H_full /= H_full[2, 2]
                    err     = self._reproj_error(H_full)
                    return H_full.astype(np.float64), err, err < 3.0
            except Exception:
                pass

        # Fallback : H_lines rescalée
        H_full  = np.linalg.inv(S) @ H_lines @ S
        H_full /= H_full[2, 2]
        err     = self._reproj_error(H_full)
        return H_full.astype(np.float64), err, err < 5.0

    def _reproj_error(self, H: np.ndarray) -> float:
        """
        Erreur de reprojection en mètres sur les 4 coins + centre terrain.
        Calcul non-circulaire : projette terrain→image→terrain et mesure l'écart.
        """
        corners_field = np.float32([
            [0,        0       ],
            [FIELD_W,  0       ],
            [FIELD_W,  FIELD_H ],
            [0,        FIELD_H ],
            [FIELD_W/2, FIELD_H/2],
        ])
        try:
            Hi   = np.linalg.inv(H)
            # terrain → image
            proj_img = cv2.perspectiveTransform(
                corners_field.reshape(-1, 1, 2), Hi
            ).reshape(-1, 2)
            # image → terrain
            proj_back = cv2.perspectiveTransform(
                proj_img.reshape(-1, 1, 2), H
            ).reshape(-1, 2)
            errors = np.linalg.norm(proj_back - corners_field, axis=1)
            return float(np.mean(errors))
        except Exception:
            return 999.0


# =============================================================================
# FONCTION PUBLIQUE — compatible avec le reste du projet
# =============================================================================

def calibrate_with_soccernet(video_path: str,
                              json_path: str = "calibration.json",
                              n_frames: int = 5,
                              max_error_m: float = 3.0) -> dict:
    """
    Essaie de calibrer via SoccerNet sur n_frames frames espacées.
    Retourne la meilleure homographie trouvée.

    Retourne un dict compatible avec create_calibration_from_yolo() :
      {
        "homography"         : np.ndarray (3,3),  ← numpy, pas liste
        "calibration_type"   : int,
        "reprojection_error" : float,
        "method"             : "soccernet",
        "image_points"       : [],
        "field_points"       : [],
        "n_inliers"          : 0,
        "n_points"           : 0,
        "type_nom"           : str,
        "date"               : str,
      }

    Lève RuntimeError si aucune frame ne donne un résultat acceptable.
    """
    print("\n[SN-CALIB] ══════════════════════════════════")
    print("[SN-CALIB]  Calibration SoccerNet")
    print("[SN-CALIB] ══════════════════════════════════")

    calibrator = SoccerNetCalibrator()

    # Frames espacées régulièrement sur toute la vidéo
    cap   = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"[SN-CALIB] Impossible d'ouvrir : {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    step       = max(1, total // (n_frames + 1))
    candidates = [step * i for i in range(1, n_frames + 1)
                  if step * i < total]

    best_H, best_err, best_valid = None, float("inf"), False

    for fid in candidates:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            continue

        try:
            H, valid, err = calibrator.calibrate_frame(frame)
        except Exception as e:
            print(f"[SN-CALIB] Frame {fid} — erreur inférence : {e}")
            continue

        print(f"[SN-CALIB] Frame {fid:5d} | err={err:.3f}m | valid={valid}")

        if H is not None and err < best_err:
            best_H, best_err, best_valid = H, err, valid

    if best_H is None or best_err > max_error_m:
        raise RuntimeError(
            f"[SN-CALIB] Aucune frame acceptable "
            f"(meilleure err={best_err:.3f}m > seuil={max_error_m}m)"
        )

    # Détecter le calibration_type depuis H
    calib_type = _detect_calib_type(best_H, video_path)

    qualite = ("✅ Excellente" if best_err < 1.0 else
               "✅ Bonne"      if best_err < 3.0 else
               "⚠  Acceptable")
    print(f"[SN-CALIB] Erreur finale : {best_err:.3f}m  {qualite}")
    print(f"[SN-CALIB] Type vue      : {calib_type}")
    print("[SN-CALIB] ══════════════════════════════════")

    result = {
        "calibration_type":   calib_type,
        "type_nom":           "SoccerNet SegmentationNetwork",
        "homography":         best_H,          # numpy array (pas .tolist())
        "reprojection_error": float(best_err),
        "n_inliers":          0,
        "n_points":           0,
        "image_points":       np.float32([]),
        "field_points":       np.float32([]),
        "method":             "soccernet",
        "date":               datetime.now().isoformat(),
    }

    # Sauvegarder en JSON (homography converti en liste pour JSON)
    result_json = {**result,
                   "homography":    best_H.tolist(),
                   "image_points":  [],
                   "field_points":  []}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)
    print(f"[SN-CALIB] ✔ Sauvegardé → {json_path}")

    return result


# =============================================================================
# UTILITAIRE INTERNE
# =============================================================================

def _detect_calib_type(H: np.ndarray, video_path: str) -> int:
    """
    Détecte le calibration_type depuis la projection des coins terrain.
    """
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return 1

    img_w, img_h = frame.shape[1], frame.shape[0]

    try:
        Hi = np.linalg.inv(H)
        corners = np.float32([
            [0, 0], [FIELD_W, 0], [FIELD_W, FIELD_H], [0, FIELD_H]
        ]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(corners, Hi).reshape(-1, 2)

        visible = sum(
            1 for p in proj
            if 0 <= p[0] <= img_w and 0 <= p[1] <= img_h
        )

        if visible == 4:
            return 1   # terrain complet
        xs = [p[0] for p in proj]
        if max(xs) < img_w * 0.6:
            return 2   # surface gauche
        if min(xs) > img_w * 0.4:
            return 3   # surface droite
        return 4       # demi-terrain

    except Exception:
        return 1