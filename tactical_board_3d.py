"""
=============================================================================
TACTICAL BOARD 3D - VUE ISOMÉTRIQUE - FOOTBALL ANALYSIS
=============================================================================
Rendu purement NumPy/OpenCV, aucune dépendance OpenGL.
Terrain projeté en isométrique, joueurs représentés par des cylindres 2.5D.
=============================================================================
"""

import cv2
import numpy as np

# =============================================================================
# CONSTANTES
# =============================================================================

FIELD_W = 105.0
FIELD_H = 68.0

# Couleurs terrain
COLOR_GRASS_LIGHT  = (60,  160, 60)
COLOR_GRASS_DARK   = (45,  130, 45)
COLOR_LINE         = (255, 255, 255)
COLOR_GOAL_POST    = (220, 220, 220)
COLOR_SHADOW       = (30,   90, 30)
COLOR_BG           = (20,   20, 20)

# =============================================================================
# PROJECTION ISOMÉTRIQUE
# =============================================================================

class IsoCamera:
    """
    Caméra isométrique fixe avec auto-centrage dynamique.
    """
    # J'ai augmenté le 'scale' de 5.5 à 7.0 pour plus de clarté
    def __init__(self, canvas_w=900, canvas_h=600,
                 angle_x=55.0, angle_z=35.0, scale=7.0):
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.angle_x  = np.radians(angle_x)  # inclinaison verticale
        self.angle_z  = np.radians(angle_z)  # rotation horizontale
        self.scale    = scale

        self._build_matrix()
        self._auto_center() # Nouvelle méthode pour centrer parfaitement

    def _build_matrix(self):
        ax, az = self.angle_x, self.angle_z
        # Rotation Z puis X
        Rz = np.array([
            [ np.cos(az), -np.sin(az), 0],
            [ np.sin(az),  np.cos(az), 0],
            [          0,           0, 1],
        ])
        Rx = np.array([
            [1,           0,            0],
            [0,  np.cos(ax), -np.sin(ax)],
            [0,  np.sin(ax),  np.cos(ax)],
        ])
        self.M = Rx @ Rz

    def _auto_center(self):
        """Calcule les offsets ox et oy pour centrer parfaitement le terrain."""
        # 1. On définit les 4 coins du terrain (en mètres)
        corners = [
            (0, 0, 0),
            (FIELD_W, 0, 0),
            (FIELD_W, FIELD_H, 0),
            (0, FIELD_H, 0)
        ]
        
        raw_px, raw_py = [], []
        
        # 2. On projette les coins sans aucun offset
        for x, y, z in corners:
            xc = x - FIELD_W / 2
            yc = y - FIELD_H / 2
            v = self.M @ np.array([xc, yc, z])
            # Projection brute
            px = v[0] * self.scale
            py = -v[2] * self.scale - v[1] * self.scale * 0.15
            raw_px.append(px)
            raw_py.append(py)
            
        # 3. On trouve le centre de cette "boîte englobante"
        center_x = (min(raw_px) + max(raw_px)) / 2.0
        center_y = (min(raw_py) + max(raw_py)) / 2.0
        
        # 4. On ajuste l'origine pour que ce centre s'aligne avec le centre du canvas
        self.ox = (self.canvas_w / 2.0) - center_x
        self.oy = (self.canvas_h / 2.0) - center_y

    def project(self, x3d, y3d, z3d=0.0):
        """3D terrain (mètres) → pixel canvas (int, int)"""
        xc = x3d - FIELD_W / 2
        yc = y3d - FIELD_H / 2
        
        v = self.M @ np.array([xc, yc, z3d])
        
        # On utilise nos ox et oy parfaitement calculés
        px = int(self.ox + v[0] * self.scale)
        py = int(self.oy - v[2] * self.scale - v[1] * self.scale * 0.15)
        return px, py

    def project_f(self, x3d, y3d, z3d=0.0):
        """Même chose mais retourne floats."""
        xc = x3d - FIELD_W / 2
        yc = y3d - FIELD_H / 2
        v = self.M @ np.array([xc, yc, z3d])
        px = self.ox + v[0] * self.scale
        py = self.oy - v[2] * self.scale - v[1] * self.scale * 0.15
        return px, py


# =============================================================================
# DESSIN TERRAIN 3D
# =============================================================================

def _poly(canvas, pts_3d, cam, color, alpha=1.0, filled=True, thickness=1):
    pts_2d = np.array([cam.project(x, y, z) for x, y, z in pts_3d], np.int32)
    if filled:
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts_2d], color)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    else:
        cv2.polylines(canvas, [pts_2d], True, color, thickness, cv2.LINE_AA)


def _line3d(canvas, p1, p2, cam, color, thickness=1):
    a = cam.project(*p1)
    b = cam.project(*p2)
    cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)


def _circle3d(canvas, cx, cy, radius, cam, color, thickness=1, n=48):
    pts = []
    for i in range(n):
        a = 2 * np.pi * i / n
        pts.append((cx + radius * np.cos(a), cy + radius * np.sin(a), 0.0))
    pts_2d = np.array([cam.project(*p) for p in pts], np.int32)
    cv2.polylines(canvas, [pts_2d], True, color, thickness, cv2.LINE_AA)


def _arc3d(canvas, cx, cy, radius, a_start, a_end, cam, color, thickness=1, n=32):
    pts = []
    for i in range(n + 1):
        a = np.radians(a_start + (a_end - a_start) * i / n)
        pts.append((cx + radius * np.cos(a), cy + radius * np.sin(a), 0.0))
    pts_2d = np.array([cam.project(*p) for p in pts], np.int32)
    cv2.polylines(canvas, [pts_2d], False, color, thickness, cv2.LINE_AA)


def draw_field_3d(cam: IsoCamera) -> np.ndarray:
    """Dessine le terrain complet en vue isométrique. Retourne un canvas BGR."""
    canvas = np.zeros((cam.canvas_h, cam.canvas_w, 3), dtype=np.uint8)
    canvas[:] = COLOR_BG

    fw, fh = FIELD_W, FIELD_H

    # ── Gazon avec bandes alternées ──────────────────────────
    n_strips = 10
    strip_w  = fw / n_strips
    for i in range(n_strips):
        x0 = i * strip_w
        x1 = x0 + strip_w
        col = COLOR_GRASS_LIGHT if i % 2 == 0 else COLOR_GRASS_DARK
        _poly(canvas, [
            (x0, 0,  0), (x1, 0,  0),
            (x1, fh, 0), (x0, fh, 0),
        ], cam, col)

    lc = COLOR_LINE
    lw = 2

    # ── Bordure terrain ───────────────────────────────────────
    _poly(canvas, [(0,0,0),(fw,0,0),(fw,fh,0),(0,fh,0)], cam, lc, filled=False, thickness=lw)

    # ── Ligne médiane ─────────────────────────────────────────
    _line3d(canvas, (fw/2, 0, 0), (fw/2, fh, 0), cam, lc, lw)

    # ── Rond central ──────────────────────────────────────────
    _circle3d(canvas, fw/2, fh/2, 9.15, cam, lc, lw)
    _dot3d(canvas, fw/2, fh/2, cam, lc, r=3)

    # ── Surfaces de réparation ────────────────────────────────
    for x0, x1 in [(0, 16.5), (fw-16.5, fw)]:
        y0 = (fh - 40.32) / 2
        y1 = (fh + 40.32) / 2
        _poly(canvas, [(x0,y0,0),(x1,y0,0),(x1,y1,0),(x0,y1,0)], cam, lc, filled=False, thickness=lw)
        # Petite surface
        sy0 = (fh - 18.32) / 2
        sy1 = (fh + 18.32) / 2
        sx0 = 0    if x0 == 0 else fw - 5.5
        sx1 = 5.5  if x0 == 0 else fw
        _poly(canvas, [(sx0,sy0,0),(sx1,sy0,0),(sx1,sy1,0),(sx0,sy1,0)], cam, lc, filled=False, thickness=lw)

    # ── Arcs ──────────────────────────────────────────────────
    _arc3d(canvas, 16.5,    fh/2, 9.15, -53,  53,  cam, lc, lw)
    _arc3d(canvas, fw-16.5, fh/2, 9.15, 127, 233,  cam, lc, lw)

    # ── Points de penalty ─────────────────────────────────────
    _dot3d(canvas, 11.0,    fh/2, cam, lc, r=3)
    _dot3d(canvas, fw-11.0, fh/2, cam, lc, r=3)

    # ── Buts (poteaux + filet) ────────────────────────────────
    goal_h_m = 2.44   # hauteur but en mètres (échelle 3D)
    goal_w   = 7.32
    gc       = COLOR_GOAL_POST
    depth    = 2.0    # profondeur filet

    for side, xg, xnet in [(1, 0.0, -depth), (-1, fw, fw+depth)]:
        gy0 = (fh - goal_w) / 2
        gy1 = (fh + goal_w) / 2
        # Poteaux
        _line3d(canvas, (xg, gy0, 0), (xg, gy0, goal_h_m), cam, gc, 2)
        _line3d(canvas, (xg, gy1, 0), (xg, gy1, goal_h_m), cam, gc, 2)
        # Barre transversale
        _line3d(canvas, (xg, gy0, goal_h_m), (xg, gy1, goal_h_m), cam, gc, 2)
        # Filet (simplifié)
        net_col = (180, 180, 180)
        for yy in np.linspace(gy0, gy1, 5):
            _line3d(canvas, (xg, yy, 0), (xnet, yy, 0),         cam, net_col, 1)
            _line3d(canvas, (xg, yy, goal_h_m), (xnet, yy, 0),  cam, net_col, 1)
        for xx in np.linspace(xg, xnet, 4):
            _line3d(canvas, (xx, gy0, 0), (xx, gy1, 0),         cam, net_col, 1)

    return canvas


def _dot3d(canvas, x, y, cam, color, r=4, z=0.0):
    px, py = cam.project(x, y, z)
    cv2.circle(canvas, (px, py), r, color, -1, cv2.LINE_AA)


# =============================================================================
# DESSIN JOUEURS 3D (cylindre 2.5D)
# =============================================================================

PLAYER_HEIGHT = 1.8   # mètres
PLAYER_RADIUS = 0.4

def draw_player_3d(canvas, xm, ym, label, color, cam,
                   speed=0.0, has_ball=False):
    """
    Dessine un joueur comme un cylindre aplati en isométrique.
    - Ombre au sol
    - Corps (ellipse colorée)
    - Tête (cercle)
    - Étiquette + vitesse
    """
    print(f"Rendu 3D -> X:{xm} Y:{ym}")
    
    px_base, py_base = cam.project(xm, ym, 0.0)
    px_top,  py_top  = cam.project(xm, ym, PLAYER_HEIGHT)
    px_mid,  py_mid  = cam.project(xm, ym, PLAYER_HEIGHT * 0.6)

    # Ombre
    cv2.ellipse(canvas, (px_base, py_base + 2),
                (8, 3), 0, 0, 360, COLOR_SHADOW, -1, cv2.LINE_AA)

    # Corps (rectangle vertical aplati)
    body_w = 7
    body_h = abs(py_top - py_base)
    body_pts = np.array([
        [px_base - body_w, py_base],
        [px_base + body_w, py_base],
        [px_top  + body_w, py_top ],
        [px_top  - body_w, py_top ],
    ], np.int32)
    cv2.fillPoly(canvas, [body_pts], color, cv2.LINE_AA)
    cv2.polylines(canvas, [body_pts], True, (0,0,0), 1, cv2.LINE_AA)

    # Tête
    head_r = 5
    cv2.circle(canvas, (px_top, py_top - head_r),
               head_r, color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (px_top, py_top - head_r),
               head_r, (0,0,0), 1, cv2.LINE_AA)

    # Ballon
    if has_ball:
        cv2.circle(canvas, (px_base + 10, py_base - 2),
                   5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px_base + 10, py_base - 2),
                   5, (0, 0, 0), 1, cv2.LINE_AA)

    # Étiquette
    txt = str(label)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    tx = px_top - tw // 2
    ty = py_top - head_r * 2 - 4
    cv2.rectangle(canvas, (tx-2, ty-th-2), (tx+tw+2, ty+2), (0,0,0), -1)
    cv2.putText(canvas, txt, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255,255,255), 1, cv2.LINE_AA)

    # Vitesse (sous les pieds)
    if speed > 0:
        sc = (0,255,0) if speed < 20 else (0,140,255) if speed < 28 else (0,0,255)
        cv2.putText(canvas, f"{speed:.0f}",
                    (px_base - 8, py_base + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, sc, 1, cv2.LINE_AA)


def draw_ball_3d(canvas, xm, ym, cam):
    """Dessine le ballon avec ombre."""
    px, py = cam.project(xm, ym, 0.0)
    cv2.ellipse(canvas, (px, py+2), (6,2), 0, 0, 360, COLOR_SHADOW, -1)
    cv2.circle(canvas, (px, py), 5, (0,255,255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px, py), 5, (0,0,0), 1, cv2.LINE_AA)


# =============================================================================
# TACTICAL BOARD 3D — API PRINCIPALE
# =============================================================================

# Caméra globale partagée
_cam = None
_base_field = None


def init_tactical_board_3d(canvas_w=900, canvas_h=600,
                            angle_x=55.0, angle_z=35.0, scale=5.5):
    """
    À appeler une fois avant la boucle de tracking.
    Pré-calcule le terrain de base.
    """
    global _cam, _base_field
    _cam        = IsoCamera(canvas_w, canvas_h, angle_x, angle_z, scale)
    _base_field = draw_field_3d(_cam)
    return _cam


import cv2
import numpy as np

def draw_2d_minimap(frame, players_data, H, map_width=400):
    """
    Crée une mini-map 2D et projette les joueurs dessus.
    players_data: liste de dictionnaires [{'bbox': [x1, y1, x2, y2], 'team': 'A'}, ...]
    H: La matrice d'homographie calculée par notre IA
    """
    if H is None:
        return frame

    # 1. Création du design du terrain 2D (Ratio FIFA 105x68)
    map_height = int(map_width * (68.0 / 105.0))
    minimap = np.zeros((map_height, map_width, 3), dtype=np.uint8)
    
    # Couleurs
    COLOR_FIELD = (40, 130, 40)   # Vert gazon
    COLOR_LINES = (255, 255, 255) # Lignes blanches
    
    # Remplir le fond en vert
    minimap[:] = COLOR_FIELD
    
    # Dessiner les lignes basiques du terrain
    cv2.rectangle(minimap, (0, 0), (map_width-1, map_height-1), COLOR_LINES, 2)
    cv2.line(minimap, (map_width//2, 0), (map_width//2, map_height), COLOR_LINES, 2)
    cv2.circle(minimap, (map_width//2, map_height//2), int(9.15 * map_width/105), COLOR_LINES, 2)
    
    # 2. Projection des joueurs
    for player in players_data:
        # Récupérer le centre des pieds du joueur à partir de sa bounding box
        x1, y1, x2, y2 = player['bbox']
        pied_x = (x1 + x2) / 2.0
        pied_y = y2  # Le bas de la boîte correspond aux pieds
        
        # --- LA MATHÉMATIQUE PARFAITE POUR L'HOMOGRAPHIE ---
        # cv2.perspectiveTransform gère automatiquement la division par Z !
        point_pixel = np.array([[[pied_x, pied_y]]], dtype=np.float32)
        point_metre = cv2.perspectiveTransform(point_pixel, H)
        
        x_m = point_metre[0][0][0]
        y_m = point_metre[0][0][1]
        
        # Ignorer les joueurs qui sont mathématiquement hors du stade
        if not (0 <= x_m <= 105 and 0 <= y_m <= 68):
            continue
            
        # --- MISE À L'ÉCHELLE POUR LE DESSIN 2D ---
        # On transforme les mètres (0-105) en pixels de notre minimap (0-400)
        draw_x = int((x_m / 105.0) * map_width)
        draw_y = int((y_m / 68.0) * map_height)
        
        # Choisir la couleur selon l'équipe
        team = player.get('team', 'Unknown')
        if team == 'TEAM_A':
            color = (0, 0, 255) # Rouge
        elif team == 'TEAM_B':
            color = (255, 255, 255) # Blanc
        else:
            color = (0, 0, 0) # Arbitre (Noir)
            
        # Dessiner le joueur sur la minimap 2D
        cv2.circle(minimap, (draw_x, draw_y), 5, color, -1)
        cv2.circle(minimap, (draw_x, draw_y), 5, (0,0,0), 1) # Bordure noire

    # 3. Incruster la minimap en bas à droite de l'image vidéo originale
    h_f, w_f = frame.shape[:2]
    padding = 20
    
    y_start = h_f - map_height - padding
    x_start = w_f - map_width - padding
    
    # Superposer (avec un peu de transparence si on veut, ici on le met direct)
    frame[y_start:y_start+map_height, x_start:x_start+map_width] = minimap
    
    # Mettre un petit titre
    cv2.putText(frame, "TACTICAL MAP 2D", (x_start, y_start - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame
def render_3d_board(players_3d_data, ball_pos=None):
    """
    Génère la frame 3D avec le bon design et l'ordre d'affichage (Z-sorting).
    """
    global _cam, _base_field
    if _cam is None or _base_field is None:
        return None

    # 1. Prendre une copie fraîche du terrain pré-calculé (très rapide !)
    canvas = _base_field.copy()

    # 2. Le Secret du Design : Trier les joueurs pour la profondeur (Z-Sorting)
    # On calcule leur position 'Y' sur l'écran. 
    # Ceux qui sont le plus haut sur l'écran (au fond) sont dessinés en premier.
    sorted_players = sorted(
        players_3d_data, 
        key=lambda p: _cam.project(p['field_pos'][0], p['field_pos'][1])[1]
    )

    # 3. Dessiner le ballon s'il existe (au fond ou sous les pieds)
    if ball_pos:
        draw_ball_3d(canvas, ball_pos[0], ball_pos[1], _cam)

    # 4. Dessiner les joueurs
    for p in sorted_players:
        xm, ym = p['field_pos']
        color = p['team_color']
        label = p['id']
        speed = p['speed']
        has_ball = p['has_ball']
        
        # Utilise votre superbe fonction de cylindre 2.5D
        draw_player_3d(canvas, xm, ym, label, color, _cam, speed, has_ball)

    return canvas