import numpy as np
import cv2


# ===========================================================
# CONSTANTES TERRAIN
# ===========================================================
FIELD_W   = 105.0
FIELD_H   = 68.0
BOX_W     = 16.5        # profondeur surface de réparation
BOX_H     = 40.32       # largeur surface de réparation
SMALL_W   = 5.5         # petite surface (profondeur)
SMALL_H   = 18.32       # petite surface (largeur)
GOAL_H    = 7.32        # largeur des buts
PENALTY   = 11.0        # distance point de penalty
ARC_R     = 9.15        # rayon arc surface
HALF_W    = 52.5        # demi-terrain


# ===========================================================
# COULEURS
# ===========================================================
GRASS_1   = (45, 130, 45)
GRASS_2   = (38, 110, 38)
LINE_COL  = (220, 220, 220)
GOAL_COL  = (0, 180, 255)   # buts en cyan/jaune
GOALPOST  = (0, 0, 220)     # poteaux en rouge


# ===========================================================
# HELPERS
# ===========================================================

def _stripe_background(img, wp, hp, stripe_m, scale, c1, c2, vertical=True):
    """Rayures gazon alternées."""
    sw = max(1, int(stripe_m * scale))
    if vertical:
        for i in range(0, wp, sw):
            col = c1 if (i // sw) % 2 == 0 else c2
            cv2.rectangle(img, (i, 0), (min(i + sw, wp), hp), col, -1)
    else:
        for j in range(0, hp, sw):
            col = c1 if (j // sw) % 2 == 0 else c2
            cv2.rectangle(img, (0, j), (wp, min(j + sw, hp)), col, -1)


def _draw_lines(img, lines, color, thick):
    for (x1, y1, x2, y2) in lines:
        cv2.line(img, (x1, y1), (x2, y2), color, thick)


# ===========================================================
# 1. TERRAIN COMPLET
# ===========================================================

def create_pitch(lm, wm, scale):
    """Terrain complet 105×68 avec toutes les lignes FIFA."""
    wp = int(lm * scale)
    hp = int(wm * scale)
    img = np.zeros((hp, wp, 3), dtype=np.uint8)

    _stripe_background(img, wp, hp, 5.0, scale, GRASS_1, GRASS_2, vertical=True)

    th = max(1, int(0.18 * scale))
    lc = LINE_COL
    S  = scale

    def p(xm, ym):
        return (int(xm * S), int(ym * S))

    # Bordure
    cv2.rectangle(img, p(0, 0), p(lm, wm), lc, th * 2)
    # Ligne médiane
    cv2.line(img, p(lm/2, 0), p(lm/2, wm), lc, th)
    # Rond central
    cx, cy = p(lm/2, wm/2)
    cv2.circle(img, (cx, cy), int(9.15 * S), lc, th)
    cv2.circle(img, (cx, cy), max(3, int(0.35 * S)), lc, -1)
    # Surfaces gauche
    y0l = (wm - BOX_H) / 2
    cv2.rectangle(img, p(0, y0l), p(BOX_W, y0l + BOX_H), lc, th)
    y0s = (wm - SMALL_H) / 2
    cv2.rectangle(img, p(0, y0s), p(SMALL_W, y0s + SMALL_H), lc, th)
    # Arc gauche
    ax, ay = p(BOX_W, wm / 2)
    cv2.ellipse(img, (ax, ay), (int(ARC_R*S), int(ARC_R*S)), 0, -53, 53, lc, th)
    # Point penalty gauche
    cv2.circle(img, p(PENALTY, wm / 2), max(3, int(0.35 * S)), lc, -1)
    # Surfaces droite
    cv2.rectangle(img, p(lm-BOX_W, y0l), p(lm, y0l+BOX_H), lc, th)
    cv2.rectangle(img, p(lm-SMALL_W, y0s), p(lm, y0s+SMALL_H), lc, th)
    # Arc droit
    ax2, ay2 = p(lm - BOX_W, wm / 2)
    cv2.ellipse(img, (ax2, ay2), (int(ARC_R*S), int(ARC_R*S)), 0, 127, 233, lc, th)
    # Point penalty droit
    cv2.circle(img, p(lm-PENALTY, wm/2), max(3, int(0.35*S)), lc, -1)
    # Buts (représentés comme ligne épaisse sur la ligne de but)
    gy0 = (wm - GOAL_H) / 2
    cv2.line(img, p(0, gy0), p(0, gy0+GOAL_H), GOALPOST, th*3)
    cv2.line(img, p(lm, gy0), p(lm, gy0+GOAL_H), GOALPOST, th*3)
    # Coins (arcs de coin)
    for cx_c, cy_c, ang_s, ang_e in [
        (0, 0, 0, 90), (lm, 0, 90, 180),
        (0, wm, 270, 360), (lm, wm, 180, 270)
    ]:
        px_, py_ = p(cx_c, cy_c)
        cv2.ellipse(img, (px_, py_), (int(1.0*S), int(1.0*S)), 0, ang_s, ang_e, lc, th)

    return img


# ===========================================================
# 2. SURFACE DE RÉPARATION (gauche ou droite)
# ===========================================================

def create_penalty_area_pitch(side="left", scale=12):
    """
    Dessine UNIQUEMENT la surface de réparation, avec toutes les lignes.
    side : "left" ou "right"
    Coordonnées locales : x ∈ [0, BOX_W=16.5m], y ∈ [0, BOX_H=40.32m]
    """
    S  = scale
    pw = int(BOX_W  * S)   # largeur pixel (profondeur surface)
    ph = int(BOX_H  * S)   # hauteur pixel (largeur surface)
    margin_x = int(BOX_W  * S * 0.35)   # marge à droite pour voir l'arc
    margin_y = int(BOX_H  * S * 0.08)   # marge haut/bas

    W = pw + margin_x + 2
    H = ph + margin_y * 2 + 2

    img = np.zeros((H, W, 3), dtype=np.uint8)
    # Rayures horizontales pour la surface
    _stripe_background(img, W, H, 5.0, S, GRASS_1, GRASS_2, vertical=False)

    th = max(2, int(0.18 * S))
    lc = LINE_COL

    ox = 1          # offset x (ligne de but à gauche ou droite)
    oy = margin_y   # offset y

    def p(xm, ym):
        """Mètres locaux → pixels avec offset."""
        return (ox + int(xm * S), oy + int(ym * S))

    # ── Bordure surface principale ──────────────────────────
    cv2.rectangle(img, p(0, 0), p(BOX_W, BOX_H), lc, th)

    # ── Petite surface ──────────────────────────────────────
    sy0 = (BOX_H - SMALL_H) / 2
    cv2.rectangle(img, p(0, sy0), p(SMALL_W, sy0 + SMALL_H), lc, th)

    # ── Ligne de but (poteaux en couleur) ──────────────────
    gy0 = (BOX_H - GOAL_H) / 2
    gy1 = gy0 + GOAL_H
    # Ligne de but complète
    cv2.line(img, p(0, 0), p(0, BOX_H), GOAL_COL, th)
    # Poteaux (segment entre les buts)
    cv2.line(img, p(0, gy0), p(0, gy1), GOALPOST, th * 3)

    # ── Point de penalty ───────────────────────────────────
    cv2.circle(img, p(PENALTY, BOX_H / 2), max(4, int(0.35 * S)), lc, -1)

    # ── Arc de cercle (hors surface, visible grâce à margin_x) ─
    # Le centre de l'arc est à x=BOX_W (ligne de la surface), y=BOX_H/2
    arc_cx, arc_cy = p(BOX_W, BOX_H / 2)
    # L'arc est côté extérieur (angles -53° à +53°)
    cv2.ellipse(img, (arc_cx, arc_cy),
                (int(ARC_R * S), int(ARC_R * S)),
                0, -53, 53, lc, th)

    # ── Coins ──────────────────────────────────────────────
    for (cxm, cym, a0, a1) in [
        (0, 0,     0,  90),
        (0, BOX_H, 270, 360),
    ]:
        px_, py_ = p(cxm, cym)
        cv2.ellipse(img, (px_, py_),
                    (int(1.0*S), int(1.0*S)), 0, a0, a1, lc, th)

    # Légende
    label = "Surface gauche" if side == "left" else "Surface droite"
    cv2.putText(img, label, (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)

    return img, ox, oy  # retourne aussi les offsets pour draw_player


# ===========================================================
# 3. DEMI-TERRAIN
# ===========================================================

def create_half_pitch(side="left", scale=8):
    """Demi-terrain gauche ou droit."""
    S  = scale
    wp = int(HALF_W * S)
    hp = int(FIELD_H * S)
    img = np.zeros((hp, wp, 3), dtype=np.uint8)
    _stripe_background(img, wp, hp, 5.0, S, GRASS_1, GRASS_2)

    th = max(1, int(0.18 * S))
    lc = LINE_COL

    def p(xm, ym):
        return (int(xm * S), int(ym * S))

    cv2.rectangle(img, p(0, 0), p(HALF_W, FIELD_H), lc, th * 2)
    # Ligne médiane (droite)
    cv2.line(img, p(HALF_W, 0), p(HALF_W, FIELD_H), lc, th)
    # Demi-rond central
    hx, hy = p(HALF_W, FIELD_H / 2)
    cv2.ellipse(img, (hx, hy), (int(ARC_R*S), int(ARC_R*S)), 0, 90, 270, lc, th)
    cv2.circle(img, p(HALF_W, FIELD_H/2), max(3, int(0.35*S)), lc, -1)
    # Surface
    y0 = (FIELD_H - BOX_H) / 2
    cv2.rectangle(img, p(0, y0), p(BOX_W, y0+BOX_H), lc, th)
    sy0 = (FIELD_H - SMALL_H) / 2
    cv2.rectangle(img, p(0, sy0), p(SMALL_W, sy0+SMALL_H), lc, th)
    ax, ay = p(BOX_W, FIELD_H/2)
    cv2.ellipse(img, (ax, ay), (int(ARC_R*S), int(ARC_R*S)), 0, -53, 53, lc, th)
    cv2.circle(img, p(PENALTY, FIELD_H/2), max(3, int(0.35*S)), lc, -1)
    # Ligne de but
    cv2.line(img, p(0, 0), p(0, FIELD_H), GOAL_COL, th)
    gy0 = (FIELD_H - GOAL_H) / 2
    cv2.line(img, p(0, gy0), p(0, gy0+GOAL_H), GOALPOST, th*3)

    return img


# ===========================================================
# 4. FACTORY — choisit le bon terrain selon calibration_type
# ===========================================================

def create_pitch_for_calibration(calibration_type: int, scale=None):
    """
    Retourne (img, offset_x, offset_y, field_w_m, field_h_m, scale_used).
    À appeler depuis main.py à la place de create_pitch().
    """
    if calibration_type == 1:
        s = scale or 8
        img = create_pitch(FIELD_W, FIELD_H, s)
        return img, 0, 0, FIELD_W, FIELD_H, s

    elif calibration_type == 2:
        s = scale or 14
        img, ox, oy = create_penalty_area_pitch("left", s)
        return img, ox, oy, BOX_W, BOX_H, s

    elif calibration_type == 3:
        s = scale or 14
        img, ox, oy = create_penalty_area_pitch("right", s)
        return img, ox, oy, BOX_W, BOX_H, s

    elif calibration_type == 4:
        s = scale or 8
        img = create_half_pitch("left", s)
        return img, 0, 0, HALF_W, FIELD_H, s

    else:
        s = scale or 8
        img = create_pitch(FIELD_W, FIELD_H, s)
        return img, 0, 0, FIELD_W, FIELD_H, s


# ===========================================================
# 5. DRAW PLAYER — utilise offset et field_w/h locaux
# ===========================================================

def draw_player(img, xm, ym, label, scale, pitch_w, pitch_h, speed,
                color, has_ball,
                field_w_m=FIELD_W, field_h_m=FIELD_H,
                offset_x=0, offset_y=0):
    """
    Dessine un joueur sur le terrain 2D.
    xm, ym    : coordonnées LOCALES (déjà converties en coordonnées de zone)
    offset_x/y: décalage pixel issu de create_pitch_for_calibration
    """
    px = offset_x + int(xm * scale)
    py = offset_y + int(ym * scale)

    if not (0 <= px < pitch_w and 0 <= py < pitch_h):
        return  # hors zone visible

    r = max(5, int(0.45 * scale))
    cv2.circle(img, (px, py), r, color, -1)
    cv2.circle(img, (px, py), r, (0, 0, 0), 1)
    cv2.putText(img, str(label), (px + r + 2, py - r),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    if has_ball:
        cv2.circle(img, (px, py), r + 4, (0, 255, 255), 2)


# ===========================================================
# 6. DRAW BALL
# ===========================================================

def draw_ball(pitch, xm, ym, scale, pw, ph, offset_x=0, offset_y=0):
    mx = offset_x + int(xm * scale)
    my = offset_y + int(ym * scale)
    mx = max(4, min(mx, pw - 5))
    my = max(4, min(my, ph - 5))
    cv2.circle(pitch, (mx, my), 6, (255, 255, 255), -1)
    cv2.circle(pitch, (mx, my), 6, (0, 0, 0), 1)


# ===========================================================
# 7. SHOW RESIZED
# ===========================================================

def show_resized(name, frame, mw=1200, mh=700):
    h, w = frame.shape[:2]
    s = min(mw / w, mh / h, 1.0)
    cv2.imshow(name, cv2.resize(frame, (int(w * s), int(h * s))))