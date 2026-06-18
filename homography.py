"""
=============================================================================
HOMOGRAPHY.PY — VERSION CORRIGÉE
=============================================================================
Corrections vs version originale :

  PROBLÈME 1 — Minimap : joueurs compressés à gauche
    Cause : draw_minimap() utilisait les coordonnées LOCALES retournées
    par image_to_field() (ex: 0→16.5m pour surface gauche) au lieu des
    coordonnées GLOBALES (0→105m terrain complet).
    FIX : draw_minimap() accepte field_pos_global et utilise toujours
    FIELD_W=105 / FIELD_H=68 pour le calcul pixel minimap.

  PROBLÈME 2 — image_to_field instable
    Cause : pas de vérification de cohérence du résultat.
    FIX : validation que le point projeté est dans la zone attendue
    selon le calibration_type.

  PROBLÈME 3 — Minimap ne montrait pas le terrain complet
    FIX : draw_minimap_global() dessine toujours le terrain 105×68m
    indépendamment du calibration_type.
=============================================================================
"""

import cv2
import numpy as np
import json
import os
from datetime import datetime

# =============================================================================
# CONSTANTES TERRAIN
# =============================================================================
FIELD_W            = 105.0
FIELD_H            = 68.0
BOX_DEPTH          = 16.5
PENALTY_AREA_WIDTH = 40.32
HALF_W             = 52.5
SMALL_BOX_DEPTH    = 5.5
SMALL_BOX_W        = 18.32
GOAL_H             = 7.32
PENALTY_DIST       = 11.0
TEMPLATE_SCALE     = 8
FIELD_MARGIN       = 8.0

# =============================================================================
# CONFIGURATION PAR TYPE DE CALIBRATION
# =============================================================================
CALIBRATION_CONFIGS = {
    1: {
        "nom": "Terrain complet - 11 points",
        "nb_points": 11,
        "field_w": FIELD_W,
        "field_h": FIELD_H,
        "instructions": [
            "P1 Coin haut-gauche terrain",
            "P2 Coin haut-droit terrain",
            "P3 Coin bas-gauche terrain",
            "P4 Coin bas-droit terrain",
            "P5 Ligne médiane haut",
            "P6 Ligne médiane bas",
            "P7 Centre terrain",
            "P8 Point penalty gauche",
            "P9 Point penalty droit",
            "P10 Coin surface gauche haut",
            "P11 Coin surface droite bas",
        ],
    },
    2: {
        "nom": "Surface de réparation gauche",
        "nb_points": 6,
        "field_w": BOX_DEPTH,
        "field_h": PENALTY_AREA_WIDTH,
        "instructions": [
            "P1 Coin haut-gauche grande surface",
            "P2 Coin bas-gauche grande surface",
            "P3 Coin haut-droit grande surface",
            "P4 Coin bas-droit grande surface",
            "P5 Coin haut petite surface",
            "P6 Coin bas petite surface",
        ],
    },
    3: {
        "nom": "Surface de réparation droite",
        "nb_points": 6,
        "field_w": BOX_DEPTH,
        "field_h": PENALTY_AREA_WIDTH,
        "instructions": [
            "P1 Coin haut-gauche grande surface",
            "P2 Coin bas-gauche grande surface",
            "P3 Coin haut-droit grande surface",
            "P4 Coin bas-droit grande surface",
            "P5 Coin haut petite surface",
            "P6 Coin bas petite surface",
        ],
    },
    4: {
        "nom": "Demi-terrain gauche",
        "nb_points": 6,
        "field_w": HALF_W,
        "field_h": FIELD_H,
        "instructions": [
            "P1 Coin bas-gauche",
            "P2 Coin bas-droit / médiane bas",
            "P3 Coin haut-gauche",
            "P4 Coin haut-droit / médiane haut",
            "P5 Point penalty",
            "P6 Centre de la ligne médiane",
        ],
    },
    5: {
        "nom": "Demi-terrain droit",
        "nb_points": 6,
        "field_w": HALF_W,
        "field_h": FIELD_H,
        "instructions": [
        "P1 Coin bas-gauche / médiane bas",
        "P2 Coin bas-droit",
        "P3 Coin haut-gauche / médiane haut",
        "P4 Coin haut-droit",
        "P5 Point penalty droit",
        "P6 Centre de la ligne médiane",
        ],
    },
    6: {
        "nom": "Vue latérale gauche - but/surface + médiane",
        "nb_points": 6,
        "field_w": FIELD_W,
        "field_h": FIELD_H,
        "instructions": [
            "P1 Poteau haut du but gauche",
            "P2 Poteau bas du but gauche",
            "P3 Intersection surface gauche haut avec ligne de but",
            "P4 Intersection surface gauche bas avec ligne de but",
            "P5 Intersection ligne médiane haut",
            "P6 Intersection ligne médiane bas",
        ],
    },
}

# =============================================================================
# POINTS TERRAIN DE RÉFÉRENCE
# =============================================================================
def get_field_template_points(calibration_type: int) -> np.ndarray:
    if calibration_type == 1:
        return np.float32([
            [0.0, 0.0],
            [FIELD_W, 0.0],
            [0.0, FIELD_H],
            [FIELD_W, FIELD_H],
            [FIELD_W / 2, 0.0],
            [FIELD_W / 2, FIELD_H],
            [FIELD_W / 2, FIELD_H / 2],
            [11.0, FIELD_H / 2],
            [FIELD_W - 11.0, FIELD_H / 2],
            [16.5, (FIELD_H - PENALTY_AREA_WIDTH) / 2],
            [FIELD_W - 16.5, (FIELD_H + PENALTY_AREA_WIDTH) / 2],
        ])
    if calibration_type == 2:
        return np.float32([
            [0.0, 0.0],
            [0.0, PENALTY_AREA_WIDTH],
            [BOX_DEPTH, 0.0],
            [BOX_DEPTH, PENALTY_AREA_WIDTH],
            [SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH - SMALL_BOX_W) / 2],
            [SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH + SMALL_BOX_W) / 2],
        ])
    if calibration_type == 3:
        return np.float32([
            [0.0, 0.0],
            [0.0, PENALTY_AREA_WIDTH],
            [BOX_DEPTH, 0.0],
            [BOX_DEPTH, PENALTY_AREA_WIDTH],
            [BOX_DEPTH - SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH - SMALL_BOX_W) / 2],
            [BOX_DEPTH - SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH + SMALL_BOX_W) / 2],
        ])
    if calibration_type == 4:
        return np.float32([
            [0.0, FIELD_H],
            [HALF_W, FIELD_H],
            [0.0, 0.0],
            [HALF_W, 0.0],
            [11.0, FIELD_H / 2],
            [HALF_W, FIELD_H / 2],
        ])
    # ★ TYPE 5 — Demi-terrain droit (x : 52.5 → 105)
    # Coordonnées locales : x=0 correspond à la ligne médiane (52.5m global)
    #                       x=52.5 correspond à la ligne de but droite (105m global)
    if calibration_type == 5:
        return np.float32([
            [HALF_W,  FIELD_H],       # Médiane bas      (52.5, 68)
            [FIELD_W, FIELD_H],       # Coin bas-droit   (105, 68)
            [HALF_W,  0.0],           # Médiane haut     (52.5, 0)
            [FIELD_W, 0.0],           # Coin haut-droit  (105, 0)
            [FIELD_W - 11.0, FIELD_H / 2],  # Point penalty droit (94, 34)
            [HALF_W,  FIELD_H / 2],   # Centre médiane   (52.5, 34)
        ])
    if calibration_type == 6:
        return np.float32([
            [0.0, (FIELD_H - GOAL_H) / 2],
            [0.0, (FIELD_H + GOAL_H) / 2],
            [0.0, (FIELD_H - PENALTY_AREA_WIDTH) / 2],
            [0.0, (FIELD_H + PENALTY_AREA_WIDTH) / 2],
            [FIELD_W / 2, 0.0],
            [FIELD_W / 2, FIELD_H],
        ])
    return np.float32([
        [0.0, 0.0],
        [FIELD_W, 0.0],
        [0.0, FIELD_H],
        [FIELD_W, FIELD_H],
    ])
# =============================================================================
# CONVERSION COORDONNÉES LOCALES → GLOBALES
# ─────────────────────────────────────────
# image_to_field() retourne des coordonnées LOCALES selon calibration_type :
#   type 1 : déjà global (0→105, 0→68)
#   type 2 : local surface gauche (0→16.5, 0→40.32) → décaler y de 13.84
#   type 3 : local surface droite → x devient 88.5+x, y décalé
#   type 4 : demi-terrain gauche (0→52.5) → déjà global
# Cette fonction centralise la conversion une seule fois.
# =============================================================================
def local_to_global(xm, ym, calibration_type):
    y_offset = (FIELD_H - PENALTY_AREA_WIDTH) / 2  # 13.84

    if calibration_type == 2:
        return float(xm), float(ym + y_offset)

    elif calibration_type == 3:
        return float((FIELD_W - BOX_DEPTH) + xm), float(ym + y_offset)

    elif calibration_type == 5:
        # ★ CORRIGÉ — YOLO retourne déjà x en [52.5..105], pas de décalage
        return float(xm), float(ym)

    else:
        # Types 1, 4, 6 → déjà globaux
        return float(xm), float(ym)


# =============================================================================
# IMAGE → TERRAIN (coordonnées locales)
# =============================================================================
def image_to_field(point, H, calibration_type=1, strict=False):
    """
    Projette un point image vers les coordonnées terrain LOCALES via H.
    Pour les coordonnées GLOBALES, utiliser local_to_global() après.

    Retourne (x_local, y_local) ou None si hors terrain.
    """
    if H is None or point is None:
        return None

    p = np.array([point[0], point[1], 1.0], dtype=np.float64)
    result = H @ p
    if abs(result[2]) < 1e-8:
        return None

    x = result[0] / result[2]
    y = result[1] / result[2]

    if strict:
        cfg = CALIBRATION_CONFIGS.get(calibration_type, CALIBRATION_CONFIGS[1])
        fw  = cfg["field_w"]
        fh  = cfg["field_h"]
        m   = FIELD_MARGIN
        if not (-m <= x <= fw + m and -m <= y <= fh + m):
            return None

    return float(x), float(y)


# =============================================================================
# ★ MINIMAP 2D GLOBALE — CORRIGÉE
# ─────────────────────────────────
# Utilise TOUJOURS les coordonnées GLOBALES (0→105, 0→68)
# indépendamment du calibration_type.
# Les joueurs passés doivent avoir field_pos_global dans leur dict.
# =============================================================================
def draw_minimap(frame, tracked_players, ball_pos_global,
                 minimap_w=300, minimap_h=195):
    """
    Dessine la minimap terrain complet 105×68m en bas à droite du frame.

    tracked_players : liste de dicts avec au minimum :
        - field_pos_global : (xg, yg) en coordonnées GLOBALES 0→105, 0→68
        - team_color       : tuple BGR
        - has_ball         : bool (optionnel)
        - id               : int/str (optionnel)

    ball_pos_global : (xg, yg) coordonnées GLOBALES du ballon, ou None
    """
    # ── Fond gazon avec bandes ────────────────────────────────────────────
    mm = np.zeros((minimap_h, minimap_w, 3), dtype=np.uint8)
    n_bands = 14
    bw = minimap_w // n_bands
    for i in range(n_bands):
        col = (34, 120, 54) if i % 2 == 0 else (40, 140, 62)
        cv2.rectangle(mm, (i * bw, 0), ((i + 1) * bw, minimap_h), col, -1)

    # ── Fonction de conversion mètres → pixels minimap ────────────────────
    def m2p(xm, ym):
        px = int(np.clip(xm / FIELD_W * minimap_w, 0, minimap_w - 1))
        py = int(np.clip(ym / FIELD_H * minimap_h, 0, minimap_h - 1))
        return px, py

    lc = (255, 255, 255)
    lw = 1

    # ── Lignes du terrain ─────────────────────────────────────────────────
    # Contour
    cv2.rectangle(mm, (0, 0), (minimap_w - 1, minimap_h - 1), lc, lw)

    # Ligne médiane
    mx = minimap_w // 2
    cv2.line(mm, (mx, 0), (mx, minimap_h), lc, lw)

    # Rond central
    r = int(9.15 / FIELD_W * minimap_w)
    cv2.circle(mm, (mx, minimap_h // 2), r, lc, lw)
    cv2.circle(mm, (mx, minimap_h // 2), 2, lc, -1)

    # Surface de réparation gauche
    cv2.rectangle(mm,
                  m2p(0,        (FIELD_H - PENALTY_AREA_WIDTH) / 2),
                  m2p(BOX_DEPTH, (FIELD_H + PENALTY_AREA_WIDTH) / 2),
                  lc, lw)
    # Petite surface gauche
    cv2.rectangle(mm,
                  m2p(0,              (FIELD_H - SMALL_BOX_W) / 2),
                  m2p(SMALL_BOX_DEPTH, (FIELD_H + SMALL_BOX_W) / 2),
                  lc, lw)

    # Surface de réparation droite
    cv2.rectangle(mm,
                  m2p(FIELD_W - BOX_DEPTH, (FIELD_H - PENALTY_AREA_WIDTH) / 2),
                  m2p(FIELD_W,              (FIELD_H + PENALTY_AREA_WIDTH) / 2),
                  lc, lw)
    # Petite surface droite
    cv2.rectangle(mm,
                  m2p(FIELD_W - SMALL_BOX_DEPTH, (FIELD_H - SMALL_BOX_W) / 2),
                  m2p(FIELD_W,                    (FIELD_H + SMALL_BOX_W) / 2),
                  lc, lw)

    # Points de penalty
    cv2.circle(mm, m2p(PENALTY_DIST,          FIELD_H / 2), 2, lc, -1)
    cv2.circle(mm, m2p(FIELD_W - PENALTY_DIST, FIELD_H / 2), 2, lc, -1)

    # Arcs de cercle surfaces
    arc_r = int(9.15 / FIELD_W * minimap_w)
    cx_l, cy_l = m2p(PENALTY_DIST, FIELD_H / 2)
    cv2.ellipse(mm, (cx_l, cy_l), (arc_r, arc_r), 0, -53, 53, lc, lw)
    cx_r, cy_r = m2p(FIELD_W - PENALTY_DIST, FIELD_H / 2)
    cv2.ellipse(mm, (cx_r, cy_r), (arc_r, arc_r), 0, 127, 233, lc, lw)

    # ── Joueurs ───────────────────────────────────────────────────────────
    for player in tracked_players:
        # Priorité : field_pos_global, sinon field_pos
        fp = player.get("field_pos_global") or player.get("field_pos")
        if fp is None:
            continue

        xg, yg = fp

        # Vérifier que les coordonnées sont dans le terrain (tolérance 5m)
        if not (-5 <= xg <= FIELD_W + 5 and -5 <= yg <= FIELD_H + 5):
            continue

        # Clamp dans les limites terrain
        xg = float(np.clip(xg, 0, FIELD_W))
        yg = float(np.clip(yg, 0, FIELD_H))

        px, py = m2p(xg, yg)
        color  = player.get("team_color", (200, 200, 200))

        cv2.circle(mm, (px, py), 4, color, -1)
        cv2.circle(mm, (px, py), 4, (0, 0, 0), 1)

        # Halo si possession ballon
        if player.get("has_ball"):
            cv2.circle(mm, (px, py), 7, (0, 255, 255), 1)

        # ID joueur (petit)
        pid = player.get("id")
        if pid is not None:
            cv2.putText(mm, str(pid),
                        (px + 5, py - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25,
                        (255, 255, 255), 1)

    # ── Ballon ────────────────────────────────────────────────────────────
    if ball_pos_global is not None:
        bx, by = ball_pos_global
        if 0 <= bx <= FIELD_W and 0 <= by <= FIELD_H:
            bpx, bpy = m2p(bx, by)
            cv2.circle(mm, (bpx, bpy), 4, (255, 255, 255), -1)
            cv2.circle(mm, (bpx, bpy), 4, (0, 0, 0), 1)

    # ── Incruster dans le frame ───────────────────────────────────────────
    fh_f, fw_f = frame.shape[:2]
    x_off = fw_f - minimap_w - 10
    y_off = fh_f - minimap_h - 10

    if x_off < 0 or y_off < 0:
        return frame

    # Bordure + titre
    cv2.rectangle(frame,
                  (x_off - 2, y_off - 18),
                  (x_off + minimap_w + 2, y_off + minimap_h + 2),
                  (255, 255, 255), 2)
    cv2.putText(frame, "Minimap 2D",
                (x_off, y_off - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (200, 200, 200), 1)

    frame[y_off:y_off + minimap_h, x_off:x_off + minimap_w] = mm
    return frame


# =============================================================================
# DESSIN TEMPLATE TERRAIN (inchangé)
# =============================================================================
def draw_field_template(calibration_type: int) -> np.ndarray:
    cfg = CALIBRATION_CONFIGS.get(calibration_type, CALIBRATION_CONFIGS[1])
    fw  = cfg["field_w"]
    fh  = cfg["field_h"]
    S   = TEMPLATE_SCALE
    margin = 40

    W = int(fw * S) + margin * 2
    H = int(fh * S) + margin * 2
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:] = (34, 139, 34)

    def m2p(x, y):
        return int(x * S) + margin, int(y * S) + margin

    lc = (255, 255, 255)
    lw = 2

    def draw_full_field():
        cv2.rectangle(img, m2p(0, 0), m2p(FIELD_W, FIELD_H), lc, lw)
        cv2.line(img, m2p(FIELD_W / 2, 0), m2p(FIELD_W / 2, FIELD_H), lc, lw)
        cv2.circle(img, m2p(FIELD_W / 2, FIELD_H / 2), int(9.15 * S), lc, lw)
        cv2.circle(img, m2p(FIELD_W / 2, FIELD_H / 2), 3, lc, -1)
        cv2.rectangle(img, m2p(0, (FIELD_H - PENALTY_AREA_WIDTH) / 2),
                      m2p(16.5, (FIELD_H + PENALTY_AREA_WIDTH) / 2), lc, lw)
        cv2.rectangle(img, m2p(0, (FIELD_H - SMALL_BOX_W) / 2),
                      m2p(5.5, (FIELD_H + SMALL_BOX_W) / 2), lc, lw)
        cv2.rectangle(img, m2p(FIELD_W - 16.5, (FIELD_H - PENALTY_AREA_WIDTH) / 2),
                      m2p(FIELD_W, (FIELD_H + PENALTY_AREA_WIDTH) / 2), lc, lw)
        cv2.rectangle(img, m2p(FIELD_W - 5.5, (FIELD_H - SMALL_BOX_W) / 2),
                      m2p(FIELD_W, (FIELD_H + SMALL_BOX_W) / 2), lc, lw)
        cv2.circle(img, m2p(11.0, FIELD_H / 2), 3, lc, -1)
        cv2.circle(img, m2p(FIELD_W - 11.0, FIELD_H / 2), 3, lc, -1)

    if calibration_type in (1, 5, 6):
        draw_full_field()
    elif calibration_type == 2:
        ph = PENALTY_AREA_WIDTH
        cv2.rectangle(img, m2p(0, 0), m2p(BOX_DEPTH, ph), lc, lw)
        cv2.rectangle(img, m2p(0, (ph - SMALL_BOX_W) / 2),
                      m2p(SMALL_BOX_DEPTH, (ph + SMALL_BOX_W) / 2), lc, lw)
        cv2.circle(img, m2p(PENALTY_DIST, ph / 2), 4, lc, -1)
    elif calibration_type == 3:
        ph = PENALTY_AREA_WIDTH
        cv2.rectangle(img, m2p(0, 0), m2p(BOX_DEPTH, ph), lc, lw)
        cv2.rectangle(img, m2p(BOX_DEPTH - SMALL_BOX_DEPTH, (ph - SMALL_BOX_W) / 2),
                      m2p(BOX_DEPTH, (ph + SMALL_BOX_W) / 2), lc, lw)
        cv2.circle(img, m2p(BOX_DEPTH - PENALTY_DIST, ph / 2), 4, lc, -1)
    elif calibration_type == 4:
        cv2.rectangle(img, m2p(0, 0), m2p(HALF_W, FIELD_H), lc, lw)
        cv2.line(img, m2p(HALF_W, 0), m2p(HALF_W, FIELD_H), lc, lw + 1)
        cv2.ellipse(img, m2p(HALF_W, FIELD_H / 2),
                    (int(9.15 * S), int(9.15 * S)), 0, 90, 270, lc, lw)
        cv2.rectangle(img, m2p(0, (FIELD_H - PENALTY_AREA_WIDTH) / 2),
                      m2p(16.5, (FIELD_H + PENALTY_AREA_WIDTH) / 2), lc, lw)
        cv2.circle(img, m2p(11.0, FIELD_H / 2), 4, lc, -1)

    refs = get_field_template_points(calibration_type)
    for i, (x, y) in enumerate(refs, 1):
        if 0 <= x <= fw and 0 <= y <= fh:
            cv2.circle(img, m2p(x, y), 5, (0, 255, 0), -1)
            cv2.putText(img, f"P{i}", (m2p(x, y)[0] + 4, m2p(x, y)[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    cv2.putText(img, cfg["nom"], (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
    return img


# =============================================================================
# HOMOGRAPHIE
# =============================================================================
def compute_homography(src_points, dst_points):
    src_points = np.asarray(src_points, dtype=np.float32)
    dst_points = np.asarray(dst_points, dtype=np.float32)

    if len(src_points) < 4:
        raise ValueError("Il faut au moins 4 points image.")
    if len(src_points) != len(dst_points):
        raise ValueError("Nombre de points image et terrain différent.")

    H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)
    if H is None:
        raise ValueError("Homographie invalide.")

    errors = []
    for pt_src, pt_dst in zip(src_points, dst_points):
        p = H @ np.array([pt_src[0], pt_src[1], 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-8:
            continue
        p = p / p[2]
        errors.append(np.linalg.norm(p[:2] - pt_dst))

    return H, float(np.mean(errors)) if errors else 999.0


# =============================================================================
# SAUVEGARDE / CHARGEMENT
# =============================================================================
def save_calibration(calib: dict, path: str = "calibration.json") -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)
    print(f"[CALIB] Sauvegardée → {path}")


def load_calibration(path: str = "calibration.json") -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["homography"]    = np.array(data["homography"], dtype=np.float64)
    data["image_points"]  = np.float32(data["image_points"])
    data["field_points"]  = np.float32(data["field_points"])
    return data


def load_or_create_calibration(video_path: str,
                                json_path: str = "calibration.json") -> dict:
    existing = load_calibration(json_path)
    if existing is not None:
        print(f"[CALIB] Chargée depuis {json_path} "
              f"(err={float(existing.get('reprojection_error', 999)):.3f}m)")
        rep = input("Utiliser cette calibration ? (O/n) : ").strip().lower()
        if rep != "n":
            return existing

    print("[CALIB] Lancement calibration interactive...")
    calib = interactive_homography_calibration(video_path)
    save_calibration(calib, json_path)
    return calib


# =============================================================================
# CALIBRATION INTERACTIVE
# =============================================================================
_clicked_points        = []
_current_frame_display = None


def _mouse_callback(event, x, y, flags, param):
    global _clicked_points, _current_frame_display
    nb_max = param["nb_max"]
    if event == cv2.EVENT_LBUTTONDOWN and len(_clicked_points) < nb_max:
        _clicked_points.append((x, y))
        idx = len(_clicked_points)
        cv2.circle(_current_frame_display, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(_current_frame_display, str(idx), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Calibration", _current_frame_display)


def interactive_homography_calibration(video_path: str) -> dict:
    global _clicked_points, _current_frame_display

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir : {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    print("\n" + "=" * 60)
    for k, v in CALIBRATION_CONFIGS.items():
        print(f"  {k}) {v['nom']} ({v['nb_points']} points)")
    print("=" * 60)

    while True:
        choix = input("Votre choix (1-6) : ").strip()
        if choix.isdigit() and int(choix) in CALIBRATION_CONFIGS:
            calibration_type = int(choix)
            break

    cfg       = CALIBRATION_CONFIGS[calibration_type]
    nb_points = cfg["nb_points"]

    for i, instr in enumerate(cfg["instructions"], 1):
        print(f"  {i}. {instr}")
    input("Appuie sur ENTRÉE pour ouvrir la fenêtre...")

    while True:
        _clicked_points        = []
        _current_frame_display = frame.copy()

        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Calibration", _mouse_callback,
                             {"nb_max": nb_points})
        cv2.imshow("Calibration", _current_frame_display)

        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("r"), ord("R")):
                break
            if key == 13:
                if len(_clicked_points) == nb_points:
                    cv2.destroyAllWindows()
                    src_pts = np.float32(_clicked_points)
                    dst_pts = get_field_template_points(calibration_type)
                    H, error = compute_homography(src_pts, dst_pts)
                    print(f"[CALIB] Erreur reprojection : {error:.3f}m")
                    return {
                        "calibration_type": calibration_type,
                        "type_nom":         cfg["nom"],
                        "image_points":     src_pts.tolist(),
                        "field_points":     dst_pts.tolist(),
                        "homography":       H.tolist(),
                        "reprojection_error": error,
                        "date": datetime.now().isoformat(),
                    }
        cv2.destroyAllWindows()


# =============================================================================
# DEBUG
# =============================================================================
def draw_calibration_debug(frame, src_points, calibration_type,
                            output_path="report_v4/calibration_debug.png"):
    dst_points = get_field_template_points(calibration_type)
    template   = draw_field_template(calibration_type)
    frame_dbg  = frame.copy()

    for i, (x, y) in enumerate(src_points.astype(int), 1):
        cv2.circle(frame_dbg, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(frame_dbg, str(i), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    S = TEMPLATE_SCALE
    margin = 40
    for i, (xm, ym) in enumerate(dst_points, 1):
        px = int(xm * S) + margin
        py = int(ym * S) + margin
        cv2.circle(template, (px, py), 5, (0, 0, 255), -1)
        cv2.putText(template, str(i), (px + 6, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    h1, w1 = frame_dbg.shape[:2]
    h2, w2 = template.shape[:2]
    target_h = max(h1, h2)
    frame_dbg = cv2.resize(frame_dbg, (int(w1 * target_h / h1), target_h))
    template  = cv2.resize(template,  (int(w2 * target_h / h2), target_h))

    debug_img = np.hstack([frame_dbg, template])
    os.makedirs(os.path.dirname(output_path)
                if os.path.dirname(output_path) else ".", exist_ok=True)
    cv2.imwrite(output_path, debug_img)
    print(f"[DEBUG] Image debug → {output_path}")


def draw_homography_debug(frame, H):
    if H is None:
        return frame
    test_points = {
        "CG": (0, 0), "CD": (105, 0),
        "PenG": (11, 34), "Centre": (52.5, 34),
        "SurfG_H": (16.5, 13.84), "SurfG_B": (16.5, 54.16),
    }
    try:
        H_inv = np.linalg.inv(H)
    except Exception:
        return frame
    for name, pt in test_points.items():
        p  = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
        px = H_inv @ p
        if abs(px[2]) < 1e-8:
            continue
        px  = px / px[2]
        pos = (int(px[0]), int(px[1]))
        cv2.circle(frame, pos, 8, (255, 0, 255), -1)
        cv2.putText(frame, name, (pos[0] + 10, pos[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    return frame


# =============================================================================
# TRACKERS
# =============================================================================
class PlayerTracker:
    VITESSE_MAX_KMH = 32.0
    FRAMES_WARMUP   = 10
    SAUT_MAX_M      = 2.5

    def __init__(self, player_id: int, fps: float):
        self.id          = player_id
        self.fps         = fps
        self.positions   = []
        self.speeds      = []
        self.distance    = 0.0
        self.frame_count = 0

    def update(self, field_pos) -> float | None:
        self.frame_count += 1
        if field_pos is None:
            return None
        if self.frame_count <= self.FRAMES_WARMUP:
            self.positions.append(field_pos)
            return None
        if len(self.positions) == 0:
            self.positions.append(field_pos)
            return None

        prev = self.positions[-1]
        dist = np.hypot(field_pos[0] - prev[0], field_pos[1] - prev[1])
        if dist > self.SAUT_MAX_M:
            self.positions.append(field_pos)
            return None

        speed_kmh = min(dist * self.fps * 3.6, self.VITESSE_MAX_KMH)
        self.distance += dist
        self.positions.append(field_pos)
        self.speeds.append(speed_kmh)
        return speed_kmh

    @property
    def speed(self) -> float:
        return self.speeds[-1] if self.speeds else 0.0

    @property
    def avg_speed(self) -> float:
        return float(np.mean(self.speeds)) if self.speeds else 0.0


class BallStateTracker:
    def __init__(self, calibration_type=1):
        self.calibration_type = calibration_type
        self.ball_field_pos   = None
        self.is_in_play       = True

    def update(self, ball_point, H):
        self.ball_field_pos = image_to_field(
            ball_point, H,
            calibration_type=self.calibration_type,
            strict=True)
        self.is_in_play = self.ball_field_pos is not None
        return self.is_in_play


def draw_ball_status(frame, ball_tracker):
    label = "Ballon: en jeu" if ball_tracker.is_in_play else "Ballon: non detecte"
    color = (0, 255, 0) if ball_tracker.is_in_play else (0, 0, 255)
    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame


def filter_ghost_tracks(trackers, min_frames=10, min_distance_m=1.0):
    filtered = {}
    for pid, tracker in trackers.items():
        if (getattr(tracker, "frame_count", 0) >= min_frames and
                getattr(tracker, "distance", 0.0) >= min_distance_m):
            filtered[pid] = tracker
    print(f"[CLEAN] {len(trackers)-len(filtered)} tracks fantômes supprimés")
    return filtered