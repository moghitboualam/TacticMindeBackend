"""
=============================================================================
MODULE HOMOGRAPHIE INTERACTIF - FOOTBALL ANALYSIS
=============================================================================
Auteur      : Généré pour intégration avec YOLOv8 + ByteTrack
Compatible  : Windows / Linux, OpenCV 4.x
Description : Calibration homographie interactive, conversion image→terrain,
              minimap 2D, export JSON, intégration tracking.
=============================================================================
"""

import cv2
import numpy as np
import json
import os
from datetime import datetime

# =============================================================================
# CONSTANTES TERRAIN (dimensions FIFA en mètres)
# =============================================================================

FIELD_W = 105.0   # largeur terrain complet (m)
FIELD_H = 68.0    # hauteur terrain complet (m)
BOX_DEPTH = 16.5
PENALTY_AREA_WIDTH = 40.32   # profondeur surface de réparation (m)
HALF_W  = 52.5    # largeur demi-terrain (m)
SMALL_BOX_DEPTH = 5.5
SMALL_BOX_W = 18.32
GOAL_H = 7.32
PENALTY_DIST = 11.0
# Résolution pixel du template de rendu
TEMPLATE_SCALE = 8  # 1 mètre = 8 pixels
FIELD_MARGIN = 8.0

# =============================================================================
# CONFIGURATION PAR TYPE DE CALIBRATION
# =============================================================================

CALIBRATION_CONFIGS = {
    1: {
        "nom": "Terrain complet - 11 points",
        "nb_points": 11,
        "instructions": [
            "P1 Coin haut-gauche",
            "P2 Coin haut-droit",
            "P3 Coin bas-gauche",
            "P4 Coin bas-droit",
            "P5 Ligne médiane haut",
            "P6 Ligne médiane bas",
            "P7 Centre terrain",
            "P8 Point penalty gauche",
            "P9 Point penalty droit",
            "P10 Coin surface gauche haut",
            "P11 Coin surface droite bas"
        ],
        "field_w": FIELD_W,
        "field_h": FIELD_H,
    },
    2: {
        "nom": "Surface de réparation gauche",
        "nb_points": 6,
        "instructions": [
            "P1 - Coin HAUT-GAUCHE de la surface",
            "P2 - Coin BAS-GAUCHE de la surface",
            "P3 - Coin HAUT-DROIT de la surface",
            "P4 - Coin BAS-DROIT de la surface",
            "P5 - Coin HAUT de la PETITE surface",
            "P6 - Coin BAS de la PETITE surface",
        ],
        "field_w": BOX_DEPTH,
        "field_h": PENALTY_AREA_WIDTH,
    },
    3: {
        "nom":          "Surface de réparation droite",
        "nb_points":    6,
        "instructions": [
            "P1 - Coin HAUT-GAUCHE de la surface",
            "P2 - Coin BAS-GAUCHE de la surface",
            "P3 - Coin HAUT-DROIT de la surface",
            "P4 - Coin BAS-DROIT de la surface",
            "P5 - Coin HAUT de la PETITE surface",
            "P6 - Coin BAS de la PETITE surface",
        ],
        "field_w": BOX_DEPTH,
        "field_h": PENALTY_AREA_WIDTH,
    },
    4: {
        "nom":          "Demi-terrain",
        "nb_points":    6,
        "instructions": [
            "Coin bas-gauche", "Coin bas-droit",
            "Coin haut-gauche", "Coin haut-droit",
            "Centre-gauche (ligne médiane)", "Centre-droit (ligne médiane)"
        ],
        "field_w": HALF_W,
        "field_h": FIELD_H,
    },
    5: {
        "nom":          "Calibration personnalisée",
        "nb_points":    4,
        "field_w": FIELD_W,
        "field_h": FIELD_H,
        "instructions": [
            "Point 1", "Point 2", "Point 3", "Point 4"
        ],
        
    },
    # Dans CALIBRATION_CONFIGS, ajouter :
    6: {
        "nom": "Vue latérale gauche - surface + médiane",
        "nb_points": 6,
        "field_w": FIELD_H,   # ← inverser : 68m devient la "largeur" affichée
        "field_h": FIELD_W,   # ←
        "instructions": [
            "P1 - Coin BUT haut-gauche (poteau)",
            "P2 - Coin BUT bas-gauche (poteau)",
            "P3 - Coin surface grande haut-gauche",
            "P4 - Coin surface grande bas-gauche",
            "P5 - Intersection ligne médiane HAUT",
            "P6 - Intersection ligne médiane BAS",
        ],
        
},


}
# =============================================================================
# 1. DESSIN DU TEMPLATE 2D SELON LE TYPE DE CALIBRATION
# =============================================================================

def draw_field_template(calibration_type: int) -> np.ndarray:
    """
    Dessine le bon modèle 2D du terrain selon le type de calibration choisi.
    Retourne une image BGR numpy array.
    """
    cfg = CALIBRATION_CONFIGS[calibration_type]
    fw = cfg["field_w"]
    fh = cfg["field_h"]
    S  = TEMPLATE_SCALE

    W = int(fw * S) + 80
    H = int(fh * S) + 80
    margin = 40

    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:] = (34, 139, 34)  # vert gazon

    def m2p(x_m, y_m):
        """Mètres → pixels (avec marge)"""
        return (int(x_m * S) + margin, int(y_m * S) + margin)

    lc  = (255, 255, 255)  # couleur lignes
    lw  = 2                 # épaisseur

    if calibration_type == 1:
        # ---- TERRAIN COMPLET ----
        # Bordures
        cv2.rectangle(img, m2p(0, 0), m2p(fw, fh), lc, lw)
        # Ligne médiane
        cv2.line(img, m2p(fw/2, 0), m2p(fw/2, fh), lc, lw)
        # Rond central
        cx, cy = m2p(fw/2, fh/2)
        cv2.circle(img, (cx, cy), int(9.15 * S), lc, lw)
        cv2.circle(img, (cx, cy), 3, lc, -1)
        # Surface gauche
        cv2.rectangle(img, m2p(0, (fh-40.32)/2), m2p(16.5, (fh+40.32)/2), lc, lw)
        cv2.rectangle(img, m2p(0, (fh-18.32)/2), m2p(5.5,  (fh+18.32)/2), lc, lw)
        # Surface droite
        cv2.rectangle(img, m2p(fw-16.5, (fh-40.32)/2), m2p(fw, (fh+40.32)/2), lc, lw)
        cv2.rectangle(img, m2p(fw-5.5,  (fh-18.32)/2), m2p(fw, (fh+18.32)/2), lc, lw)
        # Arcs surface (approximation arc 9.15m)
        for cx_arc, start_a, end_a in [(16.5, -53, 53), (fw-16.5, 127, 233)]:
            px, py = m2p(cx_arc, fh/2)
            cv2.ellipse(img, (px, py), (int(9.15*S), int(9.15*S)),
                        0, start_a, end_a, lc, lw)
        # Points de penalty
        for px_m in [11.0, fw-11.0]:
            cv2.circle(img, m2p(px_m, fh/2), 3, lc, -1)

    elif calibration_type == 2:
        pw = BOX_DEPTH          # 16.5m
        ph = PENALTY_AREA_WIDTH # 40.32m

        W = int(pw * S) + margin * 2
        H = int(ph * S) + margin * 2
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[:] = (34, 139, 34)

        def m2p(x, y):
            return (int(x * S) + margin, int(y * S) + margin)

        lc, lw = (255, 255, 255), 2

        # Bordure surface
        cv2.rectangle(img, m2p(0, 0), m2p(pw, ph), lc, lw)
        # Ligne de but (à gauche, x=0)
        cv2.line(img, m2p(0, 0), m2p(0, ph), (0, 255, 255), lw + 1)
        # Petite surface (5.5m de profondeur, 18.32m de large centré)
        small_y1 = (ph - 18.32) / 2
        small_y2 = (ph + 18.32) / 2
        cv2.rectangle(img, m2p(0, small_y1), m2p(5.5, small_y2), lc, lw)
        # Buts (poteaux)
        goal_y1 = (ph - 7.32) / 2
        goal_y2 = (ph + 7.32) / 2
        cv2.line(img, m2p(0, goal_y1), m2p(0, goal_y2), (0, 0, 255), lw + 2)
        # Point de penalty (à 11m de la ligne de but)
        cv2.circle(img, m2p(11.0, ph / 2), 4, lc, -1)
        # Arc (centre à x=16.5, rayon 9.15m)
        arc_px, arc_py = m2p(16.5, ph / 2)
        cv2.ellipse(img, (arc_px, arc_py),
                    (int(9.15 * S), int(9.15 * S)),
                    0, -53, 53, lc, lw)

        cv2.putText(img, cfg["nom"], (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        return img
    elif calibration_type == 3:
        pw = BOX_DEPTH
        ph = PENALTY_AREA_WIDTH

        W = int(pw * S) + margin * 2
        H = int(ph * S) + margin * 2
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[:] = (34, 139, 34)

        def m2p(x, y):
            return (int(x * S) + margin, int(y * S) + margin)

        lc, lw = (255, 255, 255), 2

        cv2.rectangle(img, m2p(0, 0), m2p(pw, ph), lc, lw)
        # Ligne de but à droite (x=pw)
        cv2.line(img, m2p(pw, 0), m2p(pw, ph), (0, 255, 255), lw + 1)
        small_y1 = (ph - 18.32) / 2
        small_y2 = (ph + 18.32) / 2
        cv2.rectangle(img, m2p(pw - 5.5, small_y1), m2p(pw, small_y2), lc, lw)
        goal_y1 = (ph - 7.32) / 2
        goal_y2 = (ph + 7.32) / 2
        cv2.line(img, m2p(pw, goal_y1), m2p(pw, goal_y2), (0, 0, 255), lw + 2)
        cv2.circle(img, m2p(pw - 11.0, ph / 2), 4, lc, -1)
        arc_px, arc_py = m2p(pw - 16.5, ph / 2)
        cv2.ellipse(img, (arc_px, arc_py),
                    (int(9.15 * S), int(9.15 * S)),
                    0, 127, 233, lc, lw)

        cv2.putText(img, cfg["nom"], (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        return img

    elif calibration_type == 4:
        # ---- DEMI-TERRAIN ----
        cv2.rectangle(img, m2p(0, 0), m2p(fw, fh), lc, lw)
        # Ligne médiane (droite)
        cv2.line(img, m2p(fw, 0), m2p(fw, fh), lc, lw+1)
        # Rond central (demi)
        cx2, cy2 = m2p(fw, fh/2)
        cv2.ellipse(img, (cx2, cy2), (int(9.15*S), int(9.15*S)), 0, 90, 270, lc, lw)
        cv2.circle(img, m2p(fw, fh/2), 3, lc, -1)
        # Surface de réparation
        cv2.rectangle(img, m2p(0, (fh-40.32)/2), m2p(16.5, (fh+40.32)/2), lc, lw)
        cv2.rectangle(img, m2p(0, (fh-18.32)/2), m2p(5.5,  (fh+18.32)/2), lc, lw)
        # Arc surface
        px, py = m2p(16.5, fh/2)
        cv2.ellipse(img, (px, py), (int(9.15*S), int(9.15*S)), 0, -53, 53, lc, lw)
        # Point penalty
        cv2.circle(img, m2p(11.0, fh/2), 4, lc, -1)
        # Ligne de but
        cv2.line(img, m2p(0, 0), m2p(0, fh), (0, 255, 255), lw+1)
    elif calibration_type == 6:
        # Vue latérale gauche — dessine terrain complet (même rendu que type 1)
        cv2.rectangle(img, m2p(0, 0), m2p(fw, fh), lc, lw)
        cv2.line(img, m2p(fw/2, 0), m2p(fw/2, fh), lc, lw)
        cx, cy = m2p(fw/2, fh/2)
        cv2.circle(img, (cx, cy), int(9.15 * S), lc, lw)
        cv2.circle(img, (cx, cy), 3, lc, -1)
        cv2.rectangle(img, m2p(0, (fh-40.32)/2), m2p(16.5, (fh+40.32)/2), lc, lw)
        cv2.rectangle(img, m2p(0, (fh-18.32)/2), m2p(5.5,  (fh+18.32)/2), lc, lw)
        cv2.rectangle(img, m2p(fw-16.5, (fh-40.32)/2), m2p(fw, (fh+40.32)/2), lc, lw)
        cv2.rectangle(img, m2p(fw-5.5,  (fh-18.32)/2), m2p(fw, (fh+18.32)/2), lc, lw)
    for cx_arc, start_a, end_a in [(16.5, -53, 53), (fw-16.5, 127, 233)]:
        px, py = m2p(cx_arc, fh/2)
        cv2.ellipse(img, (px, py), (int(9.15*S), int(9.15*S)),
                    0, start_a, end_a, lc, lw)
    for px_m in [11.0, fw-11.0]:
        cv2.circle(img, m2p(px_m, fh/2), 3, lc, -1)
    # Marquer les 6 points de référence
    refs = [
        (0.0,  (fh - GOAL_H) / 2),
        (0.0,  (fh + GOAL_H) / 2),
        (0.0,  (fh - PENALTY_AREA_WIDTH) / 2),
        (0.0,  (fh + PENALTY_AREA_WIDTH) / 2),
        (fw/2, 0.0),
        (fw/2, fh),
    ]
    for i, (xr, yr) in enumerate(refs, 1):
        cv2.circle(img, m2p(xr, yr), 5, (0, 255, 0), -1)
        cv2.putText(img, f"P{i}", (m2p(xr, yr)[0]+4, m2p(xr, yr)[1]-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    else:
        # ---- PERSONNALISÉ : terrain complet par défaut ----
        cv2.rectangle(img, m2p(0, 0), m2p(fw, fh), lc, lw)
        cv2.line(img, m2p(fw/2, 0), m2p(fw/2, fh), lc, lw)

    # Légende
    cv2.putText(img, cfg["nom"], (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
    return img


# =============================================================================
# 2. POINTS TERRAIN DE RÉFÉRENCE PAR TYPE
# =============================================================================

def get_field_template_points(calibration_type: int) -> np.ndarray:
    """
    Retourne les coordonnées terrain (en mètres) correspondant aux points
    que l'utilisateur doit cliquer, selon le type de calibration.
    Ordre identique à CALIBRATION_CONFIGS[x]["instructions"].
    """
    if calibration_type == 1:
    # Terrain complet - 11 points
        return np.float32([
            [0.0, 0.0],                         # P1 Coin haut-gauche
            [FIELD_W, 0.0],                     # P2 Coin haut-droit
            [0.0, FIELD_H],                     # P3 Coin bas-gauche
            [FIELD_W, FIELD_H],                 # P4 Coin bas-droit

            [FIELD_W / 2, 0.0],                 # P5 Ligne médiane haut
            [FIELD_W / 2, FIELD_H],             # P6 Ligne médiane bas
            [FIELD_W / 2, FIELD_H / 2],         # P7 Centre terrain

            [11.0, FIELD_H / 2],                # P8 Penalty gauche
            [FIELD_W - 11.0, FIELD_H / 2],      # P9 Penalty droit

            [16.5, (FIELD_H - 40.32) / 2],      # P10 Coin surface gauche haut
            [FIELD_W - 16.5, (FIELD_H + 40.32) / 2],  # P11 Coin surface droite bas
        ])

    elif calibration_type == 2:
        ph = PENALTY_AREA_WIDTH
        pw = BOX_DEPTH
        return np.float32([
            [0, 0],
            [0, PENALTY_AREA_WIDTH],
            [BOX_DEPTH, 0],
            [BOX_DEPTH, PENALTY_AREA_WIDTH],
            [SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH - SMALL_BOX_W) / 2],
            [SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH + SMALL_BOX_W) / 2],
        ])
    elif calibration_type == 3:
        ph = PENALTY_AREA_WIDTH
        pw = BOX_DEPTH
        return np.float32([
            [0, 0],
            [0, PENALTY_AREA_WIDTH],
            [BOX_DEPTH, 0],
            [BOX_DEPTH, PENALTY_AREA_WIDTH],
            [SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH - SMALL_BOX_W) / 2],
            [SMALL_BOX_DEPTH, (PENALTY_AREA_WIDTH + SMALL_BOX_W) / 2],
        ])

    elif calibration_type == 4:
        # Demi-terrain - 6 points
        return np.float32([
            [0,      FIELD_H],  # Coin BG
            [HALF_W, FIELD_H],  # Coin BD
            [0,      0      ],  # Coin HG
            [HALF_W, 0      ],  # Coin HD
            [HALF_W, FIELD_H],  # Centre-gauche ligne médiane bas
            [HALF_W, 0      ],  # Centre-droit ligne médiane haut
        ])
    elif calibration_type == 6:
        return np.float32([
            [(FIELD_H - GOAL_H) / 2,        0.0],      # P1 poteau haut
            [(FIELD_H + GOAL_H) / 2,        0.0],      # P2 poteau bas
            [(FIELD_H - PENALTY_AREA_WIDTH) / 2, 0.0], # P3 surface HG
            [(FIELD_H + PENALTY_AREA_WIDTH) / 2, 0.0], # P4 surface BG
            [FIELD_W / 2, 0.0],    # P5 médiane haut  → x=52.5, y=0
            [FIELD_W / 2, FIELD_H] # P6             # P6 médiane bas
        ])

    else:
        # Personnalisé - 4 coins, l'utilisateur définit lui-même
        return np.float32([
            [0,       0      ],
            [FIELD_W, 0      ],
            [0,       FIELD_H],
            [FIELD_W, FIELD_H],
        ])


# =============================================================================
# 3. CALCUL DE L'HOMOGRAPHIE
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
        raise ValueError("Homographie invalide : points mal choisis ou trop alignés.")

    errors = []
    for pt_src, pt_dst in zip(src_points, dst_points):
        p = H @ np.array([pt_src[0], pt_src[1], 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-8:
            continue
        p = p / p[2]
        errors.append(np.linalg.norm(p[:2] - pt_dst))

    error = float(np.mean(errors)) if errors else 999.0
    
    return H, error


def image_to_field(point, H, calibration_type=1, strict=False):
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
        fw = cfg["field_w"]
        fh = cfg["field_h"]
        m = FIELD_MARGIN

        if not (-m <= x <= fw + m and -m <= y <= fh + m):
            return None

    return float(x), float(y)


# =============================================================================
# 4. CALIBRATION INTERACTIVE
# =============================================================================

_clicked_points = []
_current_frame_display = None

def _mouse_callback(event, x, y, flags, param):
    global _clicked_points, _current_frame_display
    nb_max = param["nb_max"]
    if event == cv2.EVENT_LBUTTONDOWN and len(_clicked_points) < nb_max:
        _clicked_points.append((x, y))
        # Afficher le point sur l'image
        idx = len(_clicked_points)
        cv2.circle(_current_frame_display, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(_current_frame_display, str(idx), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Calibration - Cliquez les points", _current_frame_display)


def interactive_homography_calibration(video_path: str) -> dict:
    """
    Lance la calibration homographie interactive.

    Args:
        video_path : chemin vers la vidéo
    Returns:
        dict contenant type, points image, points terrain, H, erreur
    """
    global _clicked_points, _current_frame_display

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo : {video_path}")

    # Lire une frame représentative (frame 30 ou première dispo)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Impossible de lire une frame de la vidéo.")

    # ---- Menu de sélection du type ----
    print("\n" + "="*60)
    print("   CALIBRATION HOMOGRAPHIE - Sélection du type")
    print("="*60)
    for k, v in CALIBRATION_CONFIGS.items():
        print(f"  {k}) {v['nom']}  ({v['nb_points']} points)")
    print("="*60)

    while True:
        choix = input("Votre choix (1-5) : ").strip()
        if choix.isdigit() and int(choix) in CALIBRATION_CONFIGS:
            calibration_type = int(choix)
            break
        print("  ⚠  Choix invalide, entrez un nombre entre 1 et 5.")

    cfg = CALIBRATION_CONFIGS[calibration_type]
    nb_points = cfg["nb_points"]

    print(f"\n✔ Type sélectionné : {cfg['nom']}")
    print(f"  Vous devez cliquer {nb_points} points dans cet ordre :")
    for i, instr in enumerate(cfg["instructions"], 1):
        print(f"    {i}. {instr}")
    print("\n  → Appuyez sur [R] pour réinitialiser, [ENTRÉE] pour valider.")
    input("  Appuyez sur ENTRÉE pour ouvrir la fenêtre de sélection...")

    # ---- Fenêtre de clic ----
    while True:
        _clicked_points = []
        _current_frame_display = frame.copy()

        # Afficher les instructions sur la frame
        overlay_h = 30 + nb_points * 22
        overlay = _current_frame_display[:overlay_h + 10].copy()
        cv2.rectangle(_current_frame_display, (0, 0), (400, overlay_h + 10),
                      (0, 0, 0), -1)
        cv2.putText(_current_frame_display, f"{cfg['nom']} - {nb_points} points",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        for i, instr in enumerate(cfg["instructions"], 1):
            cv2.putText(_current_frame_display, f"{i}. {instr}",
                        (8, 22 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.namedWindow("Calibration - Cliquez les points", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Calibration - Cliquez les points",
                             _mouse_callback, {"nb_max": nb_points})
        cv2.imshow("Calibration - Cliquez les points", _current_frame_display)

        print(f"\n  Cliquez {nb_points} points. [R] = reset, [ENTRÉE] = valider")

        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord('r') or key == ord('R'):
                print("  🔄 Réinitialisation des points.")
                break
            if key == 13:  # ENTRÉE
                if len(_clicked_points) != nb_points:
                    print(f"  ⚠  {len(_clicked_points)}/{nb_points} points cliqués. "
                          f"Veuillez cliquer exactement {nb_points} points.")
                else:
                    cv2.destroyAllWindows()
                    print(f"  ✔ {nb_points} points validés.")
                    # Continuer vers le calcul
                    src_pts = np.float32(_clicked_points)
                    dst_pts = get_field_template_points(calibration_type)
                    H, error = compute_homography(src_pts, dst_pts)
                    print(f"  ✔ Homographie calculée | Erreur reprojection : {error:.3f} m")

                    result = {
                        "calibration_type": calibration_type,
                        "type_nom":         cfg["nom"],
                        "image_points":     src_pts.tolist(),
                        "field_points":     dst_pts.tolist(),
                        "homography":       H.tolist(),
                        "reprojection_error": error,
                        "date":             datetime.now().isoformat()
                    }
                    return result

        cv2.destroyAllWindows()


# =============================================================================
# 5. SAUVEGARDE / CHARGEMENT CALIBRATION JSON
# =============================================================================

def save_calibration(calib: dict, path: str = "calibration.json") -> None:
    """Sauvegarde la calibration dans un fichier JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)
    print(f"  💾 Calibration sauvegardée → {path}")


def load_calibration(path: str = "calibration.json") -> dict | None:
    """Charge une calibration JSON. Retourne None si inexistant."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["homography"] = np.array(data["homography"], dtype=np.float64)
    data["image_points"] = np.float32(data["image_points"])
    data["field_points"]  = np.float32(data["field_points"])
    return data


def load_or_create_calibration(video_path: str,
                                json_path: str = "calibration.json") -> dict:
    """
    Charge la calibration existante ou en lance une nouvelle.
    Demande confirmation à l'utilisateur si une calibration existe déjà.
    """
    existing = load_calibration(json_path)

    if existing is not None:
        print("\n" + "="*60)
        print("  📂 Calibration existante trouvée :")
        print(f"     Type    : {existing.get('type_nom', '?')}")
        print(f"     Date    : {existing.get('date', '?')}")
        print(f"     Erreur  : {existing.get('reprojection_error', '?'):.3f} m")
        print("="*60)
        rep = input("  Utiliser cette calibration ? (O/n) : ").strip().lower()
        if rep != "n":
            print("  ✔ Calibration chargée depuis le fichier.")
            return existing

    print("  🔧 Lancement de la calibration interactive...")
    calib = interactive_homography_calibration(video_path)
    save_calibration(calib, json_path)
    return calib


# =============================================================================
# 6. AFFICHAGE DEBUG CALIBRATION
# =============================================================================

def draw_calibration_debug(frame: np.ndarray,
                            src_points: np.ndarray,
                            calibration_type: int,
                            output_path: str = "outputs/calibration_debug.png") -> None:
    """
    Génère et sauvegarde une image de debug montrant :
    - La frame avec les points sélectionnés
    - Le template terrain correspondant
    - Les correspondances point image → point terrain
    """
    dst_points = get_field_template_points(calibration_type)
    template   = draw_field_template(calibration_type)
    cfg        = CALIBRATION_CONFIGS[calibration_type]

    frame_dbg = frame.copy()
    S = TEMPLATE_SCALE
    margin = 40

    # Dessiner les points image
    for i, (x, y) in enumerate(src_points.astype(int), 1):
        cv2.circle(frame_dbg, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(frame_dbg, str(i), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Dessiner les points terrain sur le template
    fw_m = cfg["field_w"]
    for i, (xm, ym) in enumerate(dst_points, 1):
        px = int(xm * S) + margin
        py = int(ym * S) + margin
        cv2.circle(template, (px, py), 5, (0, 0, 255), -1)
        cv2.putText(template, str(i), (px + 6, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Redimensionner pour aligner les hauteurs
    h1, w1 = frame_dbg.shape[:2]
    h2, w2 = template.shape[:2]
    target_h = max(h1, h2)

    frame_dbg = cv2.resize(frame_dbg, (int(w1 * target_h / h1), target_h))
    template  = cv2.resize(template,  (int(w2 * target_h / h2), target_h))

    # Panneau de correspondances
    corr_w = 300
    corr = np.zeros((target_h, corr_w, 3), dtype=np.uint8)
    cv2.putText(corr, "Correspondances", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    for i, ((xi, yi), (xm, ym)) in enumerate(zip(src_points, dst_points), 1):
        y_pos = 50 + (i - 1) * 28
        txt = f"{i}. px({int(xi)},{int(yi)}) → ({xm:.1f},{ym:.1f})m"
        cv2.putText(corr, txt, (8, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    debug_img = np.hstack([frame_dbg, template, corr])

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    cv2.imwrite(output_path, debug_img)
    print(f"  🖼  Image debug sauvegardée → {output_path}")


# =============================================================================
# 7. MINI-CARTE 2D AVEC POSITIONS JOUEURS
# =============================================================================

def draw_minimap(frame, tracked_players, H, calibration_type, minimap_size=(300, 200)):
    cfg  = CALIBRATION_CONFIGS[calibration_type]
    fw_m = cfg["field_w"]
    fh_m = cfg["field_h"]
    mw, mh = minimap_size

    template = draw_field_template(calibration_type)
    minimap  = cv2.resize(template, (mw, mh))

    def field_to_minimap(xm, ym):
        px = int(xm / fw_m * mw)
        py = int(ym / fh_m * mh)
        return (np.clip(px, 0, mw-1), np.clip(py, 0, mh-1))

    for player in tracked_players:
        # ← utilise field_pos déjà calculé, pas foot_point pixel
        field_pos = player.get("field_pos")
        if field_pos is None:
            continue
        xm, ym = field_pos
        if not (-2 <= xm <= fw_m + 2 and -2 <= ym <= fh_m + 2):
            continue
        mx, my = field_to_minimap(xm, ym)
        color = player.get("team_color", (255, 255, 255))
        cv2.circle(minimap, (mx, my), 5, color, -1)
        cv2.circle(minimap, (mx, my), 5, (0, 0, 0), 1)
        pid = player.get("id", "")
        if pid:
            cv2.putText(minimap, str(pid), (mx+4, my-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,0), 1)

    fh, fw = frame.shape[:2]
    x_off = fw - mw - 10
    y_off = fh - mh - 10
    cv2.rectangle(frame, (x_off-2, y_off-2),
                  (x_off+mw+2, y_off+mh+2), (255,255,255), 2)
    frame[y_off:y_off+mh, x_off:x_off+mw] = minimap
    return frame
# =============================================================================
# 8. INTÉGRATION TRACKING - TRAITEMENT PAR JOUEUR
# =============================================================================

class PlayerTracker:
    """
    Gère l'historique de position, vitesse et distance d'un joueur.
    """
    VITESSE_MAX_KMH  = 32.0   # ~sprint maximal humain
    FRAMES_WARMUP    = 10     # ignorer les premières frames
    SAUT_MAX_M       = 2.5    # déplacement max par frame à 25fps (irréaliste sinon)

    def __init__(self, player_id: int, fps: float):
        self.id         = player_id
        self.fps        = fps
        self.positions  = []   # liste de (x_m, y_m)
        self.speeds     = []   # km/h
        self.distance   = 0.0  # mètres
        self.frame_count = 0

    def update(self, field_pos: tuple | None) -> float | None:
        """
        Met à jour la position et calcule la vitesse.
        Retourne la vitesse en km/h, ou None si ignorée.
        """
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

        # Ignorer les sauts impossibles
        if dist > self.SAUT_MAX_M:
            self.positions.append(field_pos)
            return None

        # Vitesse en km/h
        speed_ms  = dist * self.fps
        speed_kmh = speed_ms * 3.6

        # Clipper à la vitesse max réaliste
        speed_kmh = min(speed_kmh, self.VITESSE_MAX_KMH)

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
        self.ball_field_pos = None
        self.is_in_play = True

    def update(self, ball_point, H):
        self.ball_field_pos = image_to_field(
            ball_point, H,
            calibration_type=self.calibration_type,
            strict=True
        )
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
        frame_count = getattr(tracker, "frame_count", 0)
        distance = getattr(tracker, "distance", 0.0)

        if frame_count < min_frames:
            continue

        if distance < min_distance_m:
            continue

        filtered[pid] = tracker

    removed = len(trackers) - len(filtered)
    print(f"[CLEAN] {removed} tracks fantômes supprimés")

    return filtered
def draw_homography_debug(frame, H):
    """ Dessine des points théoriques du terrain sur la vidéo """
    if H is None: return frame
    
    # Points théoriques (X, Y) en mètres
    # Coins de corner, penalty, centre
    test_points = {
        "Corner_HG": (0, 0), "Corner_HD": (105, 0),
        "Penalty_G": (11, 34), "Centre": (52.5, 34),
        "Surface_G_H": (16.5, 13.84), "Surface_G_B": (16.5, 54.16)
    }
    
    # Inverser la matrice pour projeter du terrain vers l'image
    try:
        H_inv = np.linalg.inv(H)
    except: return frame

    for name, pt in test_points.items():
        # Calcul de la position pixel
        p = np.array([pt[0], pt[1], 1.0])
        px = H_inv @ p
        px /= px[2]
        
        # Dessiner un cercle rose et le nom du point
        pos = (int(px[0]), int(px[1]))
        cv2.circle(frame, pos, 8, (255, 0, 255), -1)
        cv2.putText(frame, name, (pos[0]+10, pos[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    return frame

