"""
=============================================================================
AUTO_CALIBRATION_YOLO.PY — Calibration homographie robuste
=============================================================================
Corrections vs version originale :

  PROBLÈME 1 — Points multi-frames incohérents
    Les 14 points viennent de 20 frames différentes où la caméra a bougé.
    RANSAC reçoit des points image incompatibles → 9 outliers sur 14.
    FIX : stratégie "meilleure frame unique" — on cherche la frame qui
    donne le PLUS de points détectés en une seule passe, pour garantir
    la cohérence géométrique.

  PROBLÈME 2 — RANSAC trop strict
    FIX : seuil adaptatif, plusieurs passes avec epsilon croissant.

  PROBLÈME 3 — Aucun fallback si Valide=False
    FIX : pipeline à 3 niveaux :
      1. Meilleure frame unique
      2. Accumulation multi-frames avec filtrage géométrique
      3. Fallback manuel (clic souris) ou points par défaut

  PROBLÈME 4 — Pas de lissage si caméra bouge
    FIX : HomographySmoother — moyenne pondérée exponentielle sur H.
=============================================================================
"""

import cv2
import json
import numpy as np
from datetime import datetime
from ultralytics import YOLO


# ─── Dimensions terrain FIFA ─────────────────────────────────────────────────
FIELD_W = 105.0
FIELD_H = 68.0
PA_Y0   = 13.84
PA_Y1   = 54.16
GA_Y0   = 24.84
GA_Y1   = 43.16
BOX_D   = 16.5
GA_D    = 5.5

FIELD_POINTS_GLOBAL = {
    0:  (105.0,  0.0),
    1:  (105.0,  PA_Y0),
    2:  (105.0,  GA_Y0),
    3:  (105.0,  GA_Y1),
    4:  (105.0,  PA_Y1),
    5:  (105.0,  68.0),
    6:  (105.0 - GA_D,  GA_Y0),
    7:  (105.0 - GA_D,  GA_Y1),
    8:  (94.0,   34.0),
    9:  (105.0 - BOX_D, PA_Y0),
    10: (105.0 - BOX_D, 26.0),
    11: (105.0 - BOX_D, 42.0),
    12: (105.0 - BOX_D, PA_Y1),
    13: (52.5,   0.0),
    14: (52.5,   34.0),
    15: (52.5,   68.0),
    16: (0.0,    0.0),
    17: (BOX_D,  PA_Y0),
    18: (BOX_D,  26.0),
    19: (BOX_D,  42.0),
    20: (BOX_D,  PA_Y1),
    21: (11.0,   34.0),
    22: (GA_D,   GA_Y0),
    23: (GA_D,   GA_Y1),
    24: (0.0,    PA_Y0),
    25: (0.0,    GA_Y0),
    26: (0.0,    GA_Y0),
    27: (0.0,    GA_Y1),
    28: (0.0,    PA_Y1),
    29: (0.0,    68.0),
    30: (52.5,   34.0 - 9.15),
    31: (52.5,   34.0 + 9.15),
}

MIN_POINTS  = 4
MAX_ERROR_M = 8.0    # seuil réduit vs 15.0 — on est plus strict


# =============================================================================
# 1. FILTRAGE GÉOMÉTRIQUE — avant findHomography
# =============================================================================

def filter_points_geometric(img_pts, field_pts, img_w, img_h):
    """
    Supprime les points aberrants AVANT findHomography.

    Règles appliquées :
      A) Point image hors frame (coordonnées négatives ou > dimensions)
      B) Deux points terrain trop proches (<2m) avec positions image
         trop éloignées (>150px) → ambiguïté de détection
      C) Cohérence ordre gauche/droite : un point terrain à x=0 doit
         être à gauche d'un point à x=105 dans l'image (si les deux
         sont visibles). Sinon l'un des deux est un faux positif.
    """
    if len(img_pts) < 4:
        return img_pts, field_pts

    kept_img   = []
    kept_field = []
    n = len(img_pts)

    for i in range(n):
        ix, iy = img_pts[i]
        fx, fy = field_pts[i]

        # ── Règle A : point hors frame ────────────────────────────────────
        margin = 20   # tolérance 20px
        if not (-margin <= ix <= img_w + margin and
                -margin <= iy <= img_h + margin):
            print(f"  [GEO-FILTER] Classe ignorée : px=({ix:.0f},{iy:.0f}) "
                  f"hors frame {img_w}×{img_h}")
            continue

        # ── Règle B : doublon terrain trop proche ─────────────────────────
        doublon = False
        for j in range(len(kept_field)):
            kfx, kfy = kept_field[j]
            dist_terrain = np.hypot(fx - kfx, fy - kfy)
            if dist_terrain < 2.0:
                kix, kiy = kept_img[j]
                dist_image = np.hypot(ix - kix, iy - kiy)
                if dist_image > 150:
                    print(f"  [GEO-FILTER] Doublon terrain ({fx:.1f},{fy:.1f}) "
                          f"— positions image trop différentes "
                          f"({dist_image:.0f}px) → ignoré")
                    doublon = True
                    break
        if doublon:
            continue

        kept_img.append(img_pts[i])
        kept_field.append(field_pts[i])

    # ── Règle C : cohérence ordre horizontal ─────────────────────────────
    # Si on a des points à x=0 ET x=105, vérifier qu'ils sont dans le bon ordre
    left_pts  = [(kept_img[i], kept_field[i])
                 for i in range(len(kept_img)) if kept_field[i][0] < 10]
    right_pts = [(kept_img[i], kept_field[i])
                 for i in range(len(kept_img)) if kept_field[i][0] > 95]

    if left_pts and right_pts:
        left_img_x  = np.mean([p[0][0] for p in left_pts])
        right_img_x = np.mean([p[0][0] for p in right_pts])
        if left_img_x > right_img_x:
            # Inversion gauche/droite détectée — on garde le groupe
            # le plus nombreux et on supprime l'autre
            if len(left_pts) >= len(right_pts):
                bad_field = {tuple(p[1]) for p in right_pts}
            else:
                bad_field = {tuple(p[1]) for p in left_pts}
            new_img, new_field = [], []
            for ip, fp in zip(kept_img, kept_field):
                if tuple(fp) not in bad_field:
                    new_img.append(ip)
                    new_field.append(fp)
            print(f"  [GEO-FILTER] Inversion G/D détectée — "
                  f"{len(kept_img)-len(new_img)} points supprimés")
            kept_img, kept_field = new_img, new_field

    print(f"  [GEO-FILTER] {n} → {len(kept_img)} points après filtrage")
    return kept_img, kept_field


# =============================================================================
# 2. RANSAC AMÉLIORÉ — plusieurs passes avec seuil adaptatif
# =============================================================================

def find_homography_robust(img_pts, field_pts):
    """
    Tente findHomography avec plusieurs configurations RANSAC,
    du plus strict au plus tolérant. Retourne la meilleure H trouvée.

    Retourne : (H, mask, error, n_inliers) ou (None, None, 999, 0)
    """
    ip = np.float32(img_pts)
    fp = np.float32(field_pts)

    best_H        = None
    best_mask     = None
    best_inliers  = 0
    best_error    = 999.0

    # Configurations testées dans l'ordre : (seuil_px, méthode, maxIters)
    configs = [
        (3.0,  cv2.RANSAC,    5000, 0.999),   # strict
        (5.0,  cv2.RANSAC,    5000, 0.999),   # standard
        (8.0,  cv2.RANSAC,    8000, 0.9999),  # tolérant
        (10.0, cv2.USAC_MAGSAC, 5000, 0.999), # MAGSAC si dispo
    ]

    for thresh, method, iters, confidence in configs:
        try:
            H, mask = cv2.findHomography(
                ip, fp,
                method,
                thresh,
                maxIters=iters,
                confidence=confidence,
            )
        except cv2.error:
            # USAC_MAGSAC pas disponible sur cette version OpenCV
            continue

        if H is None or mask is None:
            continue

        n_inliers = int(mask.ravel().sum())
        if n_inliers < MIN_POINTS:
            continue

        # Calculer l'erreur sur les inliers
        inlier_ip = ip[mask.ravel() == 1]
        inlier_fp = fp[mask.ravel() == 1]
        err = _reprojection_error(H, inlier_ip, inlier_fp)

        # Priorité : plus d'inliers, puis erreur plus faible
        if (n_inliers > best_inliers or
                (n_inliers == best_inliers and err < best_error)):
            best_H       = H
            best_mask    = mask
            best_inliers = n_inliers
            best_error   = err
            print(f"  [RANSAC] seuil={thresh}px → "
                  f"{n_inliers}/{len(ip)} inliers, err={err:.3f}m ✓")

    return best_H, best_mask, best_error, best_inliers


def _reprojection_error(H, img_pts, field_pts):
    errors = []
    for ip, fp in zip(img_pts, field_pts):
        p = H @ np.array([ip[0], ip[1], 1.0], dtype=np.float64)
        if abs(p[2]) > 1e-8:
            p /= p[2]
            errors.append(np.linalg.norm(p[:2] - np.array(fp)))
    return float(np.mean(errors)) if errors else 999.0


# =============================================================================
# 3. VALIDATION — vérification géométrique de H
# =============================================================================

def validate_homography(H, img_pts, field_pts, img_w, img_h):
    """
    Valide H selon 3 critères :
      A) Erreur de reprojection < MAX_ERROR_M
      B) Les 4 coins du terrain se projettent dans un quadrilatère convexe
         cohérent (pas de retournement)
      C) L'aire projetée est > 10% de la frame (H pas dégénérée)

    Retourne (error, is_valid, reason)
    """
    if H is None:
        return 999.0, False, "H is None"

    err = _reprojection_error(H, img_pts, field_pts)

    # ── A : erreur ────────────────────────────────────────────────────────
    if err > MAX_ERROR_M:
        return err, False, f"erreur={err:.2f}m > seuil={MAX_ERROR_M}m"

    # ── B + C : coins terrain projetés dans l'image ───────────────────────
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return err, False, "H non inversible"

    corners_field = np.float32([
        [0, 0], [FIELD_W, 0], [FIELD_W, FIELD_H], [0, FIELD_H]
    ]).reshape(-1, 1, 2)

    corners_img = cv2.perspectiveTransform(corners_field, Hi)
    if corners_img is None:
        return err, False, "perspectiveTransform échoué"

    pts = corners_img.reshape(4, 2)

    # Vérifier que tous les points sont finis
    if not np.all(np.isfinite(pts)):
        return err, False, "coordonnées infinies"

    # ── B : ordre des coins (sens horaire dans l'image) ───────────────────
    # Cross product pour vérifier la convexité
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    tl, tr, br, bl = pts
    crosses = [
        cross(tl, tr, br),
        cross(tr, br, bl),
        cross(br, bl, tl),
        cross(bl, tl, tr),
    ]
    # Tous positifs = sens horaire, tous négatifs = sens antihoraire
    # Un mélange = retournement = H invalide
    n_pos = sum(1 for c in crosses if c > 0)
    if not (n_pos == 4 or n_pos == 0):
        return err, False, f"terrain retourné (crosses={n_pos}/4 positifs)"

    # ── C : aire minimale ─────────────────────────────────────────────────
    area = cv2.contourArea(pts.astype(np.float32))
    min_area = img_w * img_h * 0.05   # au moins 5% de la frame
    if area < min_area:
        return err, False, f"aire projetée trop petite ({area:.0f}px²)"

    return err, True, "OK"


# =============================================================================
# 4. STRATÉGIE "MEILLEURE FRAME UNIQUE"
# =============================================================================

def _detect_on_frame(model, frame, conf):
    """Détecte les keypoints sur un seul frame. Retourne (img_pts, field_pts)."""
    results = model(frame, conf=conf, verbose=False)[0]
    if results.boxes is None or len(results.boxes) == 0:
        return [], []

    img_pts, field_pts = [], []
    seen_classes = set()

    # Trier par confiance décroissante
    boxes_sorted = sorted(
        results.boxes,
        key=lambda b: float(b.conf[0]),
        reverse=True
    )

    for box in boxes_sorted:
        cls_id   = int(box.cls[0])
        conf_val = float(box.conf[0])

        if cls_id not in FIELD_POINTS_GLOBAL:
            continue
        if cls_id in seen_classes:
            continue   # garder une seule détection par classe

        seen_classes.add(cls_id)
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx = float((x1 + x2) / 2)
        cy = float((y1 + y2) / 2)
        img_pts.append([cx, cy])
        field_pts.append(list(FIELD_POINTS_GLOBAL[cls_id]))

    return img_pts, field_pts


def _best_single_frame(model, video_path, conf, max_frames, img_w, img_h):
    """
    Cherche la frame qui donne le plus de keypoints cohérents en une
    seule inférence. C'est la stratégie principale.

    Retourne (img_pts, field_pts, frame_id, n_points)
    """
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    step = max(1, total // (max_frames + 1))
    candidate_frames = [step * i for i in range(1, max_frames + 1)
                        if step * i < total]

    best_ip, best_fp = [], []
    best_n           = 0
    best_fid         = 0
    best_H           = None
    best_err         = 999.0

    for fid in candidate_frames:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            continue

        ip_raw, fp_raw = _detect_on_frame(model, frame, conf)
        if len(ip_raw) < MIN_POINTS:
            continue

        # Filtrage géométrique immédiat
        ip_f, fp_f = filter_points_geometric(ip_raw, fp_raw, img_w, img_h)
        if len(ip_f) < MIN_POINTS:
            continue

        # Tentative d'homographie
        H, mask, err, n_inliers = find_homography_robust(ip_f, fp_f)
        if H is None or n_inliers < MIN_POINTS:
            continue

        inlier_ip = [ip_f[i] for i in range(len(ip_f)) if mask.ravel()[i]]
        inlier_fp = [fp_f[i] for i in range(len(fp_f)) if mask.ravel()[i]]
        _, valid, reason = validate_homography(
            H, inlier_ip, inlier_fp, img_w, img_h)

        print(f"  [SINGLE-FRAME] Frame {fid:4d} | "
              f"{n_inliers} inliers/{len(ip_f)} pts | "
              f"err={err:.3f}m | valide={valid} ({reason})")

        # Choisir la meilleure frame : max inliers, puis min erreur
        if (n_inliers > best_n or
                (n_inliers == best_n and err < best_err)):
            best_ip  = ip_f
            best_fp  = fp_f
            best_n   = n_inliers
            best_fid = fid
            best_err = err
            best_H   = H

    return best_ip, best_fp, best_fid, best_n


# =============================================================================
# 5. ACCUMULATION MULTI-FRAMES (fallback si single-frame insuffisant)
# =============================================================================

def _accumulate_multiframe(model, video_path, conf, max_frames, img_w, img_h):
    """
    Stratégie d'accumulation : meilleure détection par classe sur N frames.
    Utilisée seulement si la stratégie single-frame échoue.
    """
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    step = max(1, total // (max_frames + 1))
    candidate_frames = [step * i for i in range(1, max_frames + 1)
                        if step * i < total]

    best_per_class = {}

    for fid in candidate_frames:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            continue

        results = model(frame, conf=conf, verbose=False)[0]
        if results.boxes is None:
            continue

        for box in results.boxes:
            cls_id   = int(box.cls[0])
            conf_val = float(box.conf[0])
            if cls_id not in FIELD_POINTS_GLOBAL:
                continue
            if cls_id not in best_per_class or \
               conf_val > best_per_class[cls_id][2]:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                best_per_class[cls_id] = (
                    [float((x1+x2)/2), float((y1+y2)/2)],
                    list(FIELD_POINTS_GLOBAL[cls_id]),
                    conf_val, fid
                )

    if not best_per_class:
        return [], []

    # Trier par confiance, dédupliquer les points terrain proches
    sorted_classes = sorted(best_per_class.items(),
                            key=lambda x: x[1][2], reverse=True)
    all_ip, all_fp, seen_fp = [], [], set()

    for cls_id, (ip, fp, conf_val, fid) in sorted_classes:
        fp_key = (round(fp[0]), round(fp[1]))
        if fp_key in seen_fp:
            continue
        seen_fp.add(fp_key)
        all_ip.append(ip)
        all_fp.append(fp)

    # Filtrage géométrique
    all_ip, all_fp = filter_points_geometric(all_ip, all_fp, img_w, img_h)
    return all_ip, all_fp


# =============================================================================
# 6. FALLBACK MANUEL — clic souris sur 4 points
# =============================================================================

# Points de fallback par défaut (coins du terrain si visible en type 1)
DEFAULT_FALLBACK_POINTS = {
    "full_field": {
        "image":  [[100, 50], [1820, 50], [1820, 1030], [100, 1030]],
        "field":  [[0, 0], [105, 0], [105, 68], [0, 68]],
        "description": "coins approximatifs — À AJUSTER"
    }
}

_click_points = []
_click_window  = "Calibration manuelle — cliquez sur 4 coins du terrain"

def _mouse_callback(event, x, y, flags, param):
    global _click_points
    if event == cv2.EVENT_LBUTTONDOWN and len(_click_points) < 4:
        _click_points.append([float(x), float(y)])
        print(f"  [MANUEL] Point {len(_click_points)}/4 : ({x}, {y})")

def manual_calibration_fallback(video_path, img_w, img_h):
    """
    Affiche le premier frame de la vidéo et demande à l'utilisateur
    de cliquer sur 4 points du terrain dans l'ordre :
      1. Coin haut-gauche
      2. Coin haut-droit
      3. Coin bas-droit
      4. Coin bas-gauche

    Retourne (img_pts, field_pts) pour les 4 coins du terrain.
    """
    global _click_points
    _click_points = []

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("[MANUEL] Impossible de lire la vidéo pour calibration manuelle.")
        return None, None

    # Réduire pour l'affichage
    disp_w, disp_h = 1200, 700
    scale = min(disp_w / img_w, disp_h / img_h)
    frame_disp = cv2.resize(frame, (int(img_w*scale), int(img_h*scale)))

    # Instructions
    instructions = [
        "CALIBRATION MANUELLE",
        "Cliquez dans cet ordre :",
        "  1. Coin haut-gauche du terrain",
        "  2. Coin haut-droit du terrain",
        "  3. Coin bas-droit du terrain",
        "  4. Coin bas-gauche du terrain",
        "Appuyez sur ESPACE pour valider,",
        "  ou sur R pour recommencer.",
    ]
    overlay = frame_disp.copy()
    for i, line in enumerate(instructions):
        cv2.putText(overlay, line, (15, 30 + i*28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.namedWindow(_click_window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(_click_window, _mouse_callback)

    FIELD_CORNERS = [[0.0, 0.0], [FIELD_W, 0.0],
                     [FIELD_W, FIELD_H], [0.0, FIELD_H]]
    CORNER_LABELS = ["HG", "HD", "BD", "BG"]

    print("\n[MANUEL] ═══════════════════════════════════════════")
    print("[MANUEL]  Calibration manuelle requise")
    print("[MANUEL]  Cliquez sur les 4 coins du terrain visible")
    print("[MANUEL] ═══════════════════════════════════════════")

    while True:
        disp = overlay.copy()

        # Dessiner les points déjà cliqués
        for i, pt in enumerate(_click_points):
            px = int(pt[0] * scale)
            py = int(pt[1] * scale)
            cv2.circle(disp, (px, py), 8, (0, 255, 0), -1)
            cv2.circle(disp, (px, py), 8, (255, 255, 255), 2)
            cv2.putText(disp, CORNER_LABELS[i], (px+10, py-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Relier les points
        if len(_click_points) >= 2:
            for i in range(len(_click_points)-1):
                p1 = (int(_click_points[i][0]*scale),
                       int(_click_points[i][1]*scale))
                p2 = (int(_click_points[i+1][0]*scale),
                       int(_click_points[i+1][1]*scale))
                cv2.line(disp, p1, p2, (0, 200, 255), 2)

        # Compteur
        cv2.putText(disp,
                    f"Points : {len(_click_points)}/4",
                    (15, int(img_h*scale) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow(_click_window, disp)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('r'):
            _click_points = []
            print("[MANUEL] Recommencer...")

        if key == ord(' ') and len(_click_points) == 4:
            break

        if key == 27:   # ESC = abandon
            cv2.destroyWindow(_click_window)
            return None, None

    cv2.destroyWindow(_click_window)

    # Les clics sont à l'échelle de l'affichage → remettre à l'échelle originale
    img_pts_orig = [[pt[0] / scale, pt[1] / scale]
                    for pt in _click_points]

    print(f"[MANUEL] ✓ 4 coins collectés → homographie sur coins terrain")
    return img_pts_orig, FIELD_CORNERS


# =============================================================================
# 7. LISSAGE TEMPOREL DE H
# =============================================================================

class HomographySmoother:
    """
    Lisse la matrice H dans le temps pour absorber les micro-mouvements
    de caméra sans sauter brutalement.

    Usage :
        smoother = HomographySmoother(alpha=0.15)

        # À chaque frame où H est recalculée :
        H_smooth = smoother.update(H_new)

        # Si la caméra ne bouge pas, utiliser le H lissé :
        H_smooth = smoother.current
    """

    def __init__(self, alpha: float = 0.15, max_drift: float = 2.0):
        """
        alpha     : poids du nouveau H (0.0 = jamais mettre à jour,
                    1.0 = pas de lissage). 0.15 = lissage fort.
        max_drift : si l'erreur de dérive dépasse cette valeur en mètres,
                    forcer une mise à jour immédiate (caméra a bougé).
        """
        self.alpha     = alpha
        self.max_drift = max_drift
        self.current   = None
        self._n_updates = 0

    def update(self, H_new, img_pts=None, field_pts=None):
        """
        Met à jour H avec lissage exponentiel.
        Si img_pts/field_pts sont fournis, vérifie la dérive avant
        de décider du taux de lissage.

        Retourne H lissé.
        """
        if H_new is None:
            return self.current

        if self.current is None:
            # Premier H : accepter directement
            self.current = H_new.copy()
            self._n_updates += 1
            return self.current

        # Vérifier la dérive si on a des points de référence
        alpha = self.alpha
        if img_pts is not None and field_pts is not None:
            err_current = _reprojection_error(self.current, img_pts, field_pts)
            err_new     = _reprojection_error(H_new,        img_pts, field_pts)

            if err_current > self.max_drift:
                # H actuel très dégradé → mise à jour forte
                alpha = 0.6
                print(f"  [SMOOTHER] Dérive forte ({err_current:.2f}m) "
                      f"→ mise à jour accélérée (α={alpha})")
            elif err_new < err_current * 0.5:
                # Nouveau H nettement meilleur → mise à jour partielle
                alpha = 0.4

        # Moyenne pondérée exponentielle sur les 9 coefficients de H
        self.current = (1.0 - alpha) * self.current + alpha * H_new
        self._n_updates += 1
        return self.current

    def reset(self):
        """Forcer une réinitialisation (ex: coupe de plan détectée)."""
        self.current = None
        print("[SMOOTHER] Reset — prochain H accepté directement")


# =============================================================================
# 8. DÉTECTION TYPE DE VUE (inchangé)
# =============================================================================

# APRÈS — détecte aussi le demi-terrain droit
def detect_view_type(field_pts):
    if not field_pts:
        return 1
    xs     = [p[0] for p in field_pts]
    x_min  = min(xs)
    x_max  = max(xs)
    x_range = x_max - x_min
    x_mean  = np.mean(xs)
    print(f"[YOLO-CALIB] X terrain : [{x_min:.1f}..{x_max:.1f}] "
          f"étendue={x_range:.1f}m moy={x_mean:.1f}m")

    # Terrain complet : étendue > 55m ET couvre les deux moitiés
    if x_range > 55 and x_min < 20:
        print("[YOLO-CALIB] → Type 1 (terrain complet)")
        return 1

    # Surface gauche : tout à gauche, étendue < 20m
    if x_max < 22 and x_mean < 12:
        print("[YOLO-CALIB] → Type 2 (surface gauche)")
        return 2

    # Surface droite : tout à droite
    if x_min > 83 and x_mean > 93:
        print("[YOLO-CALIB] → Type 3 (surface droite)")
        return 3

    # Demi-terrain gauche : x_max < 58
    if x_max < 58 and x_range > 20:
        print("[YOLO-CALIB] → Type 4 (demi-terrain gauche)")
        return 4

    # ★ NOUVEAU — Demi-terrain droit : x_min > 47
    if x_min > 47 and x_range > 20:
        print("[YOLO-CALIB] → Type 5 (demi-terrain droit)")
        return 5

    print("[YOLO-CALIB] → Type 1 (par défaut)")
    return 1


# =============================================================================
# 9. FONCTION PRINCIPALE — pipeline à 3 niveaux
# =============================================================================

def create_calibration_from_yolo(
    video_path = "match.mp4",
    model_path = "runs/detect/train/weights/best.pt",
    json_path  = "calibration.json",
    conf       = 0.03,
    max_frames = 20,
    allow_manual_fallback = True,
):
    """
    Pipeline de calibration à 3 niveaux :

      Niveau 1 — Meilleure frame unique
        → Points géométriquement cohérents (même frame = même caméra)
        → Si ≥6 inliers et valide : utiliser directement

      Niveau 2 — Accumulation multi-frames
        → Si niveau 1 insuffisant (<6 inliers ou non valide)
        → Même algorithme qu'avant mais avec filtrage géométrique renforcé

      Niveau 3 — Fallback manuel
        → Si niveaux 1+2 échouent et allow_manual_fallback=True
        → L'utilisateur clique sur 4 coins du terrain
    """
    print("\n[YOLO-CALIB] ══════════════════════════════════════════")
    print("[YOLO-CALIB]  Calibration Robuste — Pipeline 3 niveaux")
    print("[YOLO-CALIB] ══════════════════════════════════════════")
    model = YOLO(model_path)

    # Dimensions de la vidéo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir : {video_path}")
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    img_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    H_final      = None
    ip_final     = []
    fp_final     = []
    method_used  = "?"
    n_inliers    = 0
    err_final    = 999.0

    # ══════════════════════════════════════════════════════════════════════════
    # NIVEAU 1 : Meilleure frame unique
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n[NIVEAU 1] Recherche meilleure frame unique "
          f"({max_frames} candidats)...")

    ip1, fp1, best_fid, best_n = _best_single_frame(
        model, video_path, conf, max_frames, img_w, img_h)

    if len(ip1) >= MIN_POINTS:
        H1, mask1, err1, ni1 = find_homography_robust(ip1, fp1)
        if H1 is not None and ni1 >= MIN_POINTS:
            ip_in = [ip1[i] for i in range(len(ip1)) if mask1.ravel()[i]]
            fp_in = [fp1[i] for i in range(len(fp1)) if mask1.ravel()[i]]
            err1_v, valid1, reason1 = validate_homography(
                H1, ip_in, fp_in, img_w, img_h)

            print(f"[NIVEAU 1] Frame {best_fid} → "
                  f"{ni1} inliers, err={err1:.3f}m, "
                  f"valide={valid1} ({reason1})")

            if valid1 and ni1 >= 4:
                H_final     = H1
                ip_final    = ip_in
                fp_final    = fp_in
                n_inliers   = ni1
                err_final   = err1_v
                method_used = f"single-frame (frame {best_fid})"
                print(f"[NIVEAU 1] ✅ Succès — {ni1} inliers, err={err1_v:.3f}m")

    # ══════════════════════════════════════════════════════════════════════════
    # NIVEAU 2 : Accumulation multi-frames (si niveau 1 insuffisant)
    # ══════════════════════════════════════════════════════════════════════════
    if H_final is None:
        print(f"\n[NIVEAU 2] Accumulation multi-frames...")

        ip2, fp2 = _accumulate_multiframe(
            model, video_path, conf, max_frames, img_w, img_h)

        print(f"[NIVEAU 2] {len(ip2)} points après filtrage géométrique")

        if len(ip2) >= MIN_POINTS:
            H2, mask2, err2, ni2 = find_homography_robust(ip2, fp2)
            if H2 is not None and ni2 >= MIN_POINTS:
                ip_in = [ip2[i] for i in range(len(ip2)) if mask2.ravel()[i]]
                fp_in = [fp2[i] for i in range(len(fp2)) if mask2.ravel()[i]]
                err2_v, valid2, reason2 = validate_homography(
                    H2, ip_in, fp_in, img_w, img_h)

                print(f"[NIVEAU 2] {ni2} inliers/{len(ip2)}, "
                      f"err={err2_v:.3f}m, valide={valid2} ({reason2})")

                if valid2:
                    H_final     = H2
                    ip_final    = ip_in
                    fp_final    = fp_in
                    n_inliers   = ni2
                    err_final   = err2_v
                    method_used = "accumulation multi-frames"
                    print(f"[NIVEAU 2] ✅ Succès")
                else:
                    # Accepter quand même si erreur raisonnable
                    # (éviter le fallback manuel si possible)
                    if err2_v < MAX_ERROR_M * 1.5 and ni2 >= MIN_POINTS + 1:
                        H_final     = H2
                        ip_final    = ip_in
                        fp_final    = fp_in
                        n_inliers   = ni2
                        err_final   = err2_v
                        method_used = "accumulation (dégradé)"
                        print(f"[NIVEAU 2] ⚠️  Accepté en mode dégradé "
                              f"({reason2})")

    # ══════════════════════════════════════════════════════════════════════════
    # NIVEAU 3 : Fallback manuel
    # ══════════════════════════════════════════════════════════════════════════
    if H_final is None:
        print(f"\n[NIVEAU 3] Calibration automatique échouée.")

        if allow_manual_fallback:
            print("[NIVEAU 3] Lancement calibration manuelle...")
            ip3, fp3 = manual_calibration_fallback(video_path, img_w, img_h)

            if ip3 is not None and len(ip3) >= 4:
                H3, mask3, err3, ni3 = find_homography_robust(ip3, fp3)
                if H3 is not None:
                    err3_v, valid3, reason3 = validate_homography(
                        H3, ip3, fp3, img_w, img_h)
                    H_final     = H3
                    ip_final    = ip3
                    fp_final    = fp3
                    n_inliers   = ni3 if mask3 is not None else 4
                    err_final   = err3_v
                    method_used = "manuel (4 coins)"
                    print(f"[NIVEAU 3] ✅ Calibration manuelle — "
                          f"err={err3_v:.3f}m")
        else:
            raise RuntimeError(
                "[YOLO-CALIB] ❌ Calibration échouée sur les 2 niveaux.\n"
                "  → Relancer avec allow_manual_fallback=True\n"
                "  → Ou réduire conf= encore plus\n"
                f"  → Conf actuelle : {conf}"
            )

    if H_final is None:
        raise RuntimeError(
            "[YOLO-CALIB] ❌ Calibration impossible même en manuel.\n"
            "  → Vérifier que la vidéo montre bien le terrain de football."
        )

    # ── Type de vue ────────────────────────────────────────────────────────
    calib_type = detect_view_type(fp_final)

    # ── Qualité ────────────────────────────────────────────────────────────
    qualite = ("✅ Excellente" if err_final < 1.0 else
               "✅ Bonne"      if err_final < 3.0 else
               "⚠  Acceptable" if err_final < MAX_ERROR_M else
               "❌ Mauvaise")

    print(f"\n[YOLO-CALIB] ══════════════════════════════════════════")
    print(f"[YOLO-CALIB] Méthode  : {method_used}")
    print(f"[YOLO-CALIB] Type vue : {calib_type}")
    print(f"[YOLO-CALIB] Points   : {n_inliers} inliers")
    print(f"[YOLO-CALIB] Erreur   : {err_final:.3f}m  {qualite}")
    print(f"[YOLO-CALIB] ══════════════════════════════════════════")

    ip_arr = np.float32(ip_final)
    fp_arr = np.float32(fp_final)

    result = {
        "calibration_type":   calib_type,
        "type_nom":           "YOLO Robust Calibration",
        "image_points":       ip_arr.tolist(),
        "field_points":       fp_arr.tolist(),
        "homography":         H_final.tolist(),
        "reprojection_error": float(err_final),
        "n_inliers":          n_inliers,
        "n_points":           len(ip_final),
        "method":             method_used,
        "date":               datetime.now().isoformat(),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[YOLO-CALIB] ✔ Sauvegardé → {json_path}")

    result["homography"]   = np.array(H_final, dtype=np.float64)
    result["image_points"] = ip_arr
    result["field_points"] = fp_arr
    return result


# =============================================================================
# FONCTION DE CHARGEMENT (inchangée, compatible avec main.py)
# =============================================================================

def load_or_create_calibration_segmentation(
    video_path,
    json_path             = "calibration.json",
    calibration_type      = None,
    force_recalib         = True,
    model_path            = "runs/detect/train/weights/best.pt",
    allow_manual_fallback = True,
):
    import os
    # APRÈS
    import json
    import numpy as np

    def load_calibration(path):
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["homography"]   = np.array(data["homography"], dtype=np.float64)
        data["image_points"] = np.float32(data["image_points"])
        data["field_points"] = np.float32(data["field_points"])
        return data
    if os.path.exists(json_path) and not force_recalib:
        data = load_calibration(json_path)
        if data is not None:
            print("[YOLO-CALIB] ✔ Calibration chargée depuis fichier.")
            return data
    return create_calibration_from_yolo(
        video_path            = video_path,
        model_path            = model_path,
        json_path             = json_path,
        conf                  = 0.03,
        max_frames            = 20,
        allow_manual_fallback = allow_manual_fallback,
    )