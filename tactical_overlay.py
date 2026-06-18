# =============================================================================
# tactical_overlay.py — Analyse tactique complète (version corrigée)
#
# Modules :
#   1. PassDetector      — détection passes + réseau de passes
#   2. ShotDetector      — détection tirs vers le but (avec garde-fous)
#   3. TacticalOverlay   — visualisation sur frame (lignes, hull, voronoi)
#   4. TeamCompactness   — largeur/profondeur de l'équipe
#   5. Pass network minimap + Shot map export
#
# Corrections apportées vs version initiale :
#   - ShotDetector : rejet des vitesses de balle physiquement impossibles
#     (saut de tracking après perte du ballon) -> évite speed_m_s > 700km/h
#   - ShotDetector : rejet des tirs sans équipe possesseur fiable
#     (possessing_team is None) -> évite team:null dans le JSON
# =============================================================================

import cv2
import numpy as np
from collections import defaultdict, deque
from typing import Optional

try:
    from homography import FIELD_W as FW, FIELD_H as FH
except ImportError:
    FW, FH = 105.0, 68.0

try:
    from team_classifier import TEAM_A, TEAM_B, SPECIAL, UNKNOWN
except ImportError:
    TEAM_A, TEAM_B, SPECIAL, UNKNOWN = "team_a", "team_b", "special", "unknown"


# =============================================================================
# 1. PASS DETECTOR
# =============================================================================

class PassDetector:
    """
    Détecte les passes entre joueurs de la même équipe.

    Logique :
      - On suit le propriétaire actuel du ballon (closest player < seuil).
      - Quand la possession change de joueur A → joueur B :
          * même équipe → PASS
          * équipe opposée → INTERCEPTION
      - Un délai minimum entre deux passes évite les faux positifs.

    NOTE IMPORTANTE : ce détecteur fait confiance à l'équipe ("team") fournie
    dans le dict `players`. Si la classification d'équipe (team_classifier)
    n'est pas encore stabilisée (vidéo trop courte, calibration en cours),
    des passes incohérentes peuvent apparaître (ex: joueur classé team_a à
    un instant t puis team_b à t+1). Pour éviter ça, ne remplissez le dict
    `players` (côté main.py) qu'avec des joueurs dont team_clf.is_calibrated()
    est True.
    """

    POSSESSION_DIST_M = 2.0    # distance max pour "avoir la balle" (mètres)
    MIN_FRAMES_BETWEEN = 8     # délai minimum entre deux passes (~0.6 s)

    def __init__(self):
        self._owner_tid  : Optional[int] = None
        self._owner_team : Optional[str] = None
        self._cooldown   : int = 0

        # Réseau de passes : {(from_tid, to_tid): count}
        self.pass_network   : dict = defaultdict(int)
        self.passes         : list = []   # liste complète
        self.interceptions  : list = []
        self.shots          : list = []   # rempli par ShotDetector

        # Stats
        self.pass_count = {TEAM_A: 0, TEAM_B: 0}

    def update(self, ball_pos, players: dict, frame_idx: int) -> Optional[dict]:
        """
        players : {tid: {"team": str, "field_pos_global": (x,y)}}
        Retourne l'event détecté ou None.
        """
        if self._cooldown > 0:
            self._cooldown -= 1

        if ball_pos is None or not players:
            return None

        bx, by = ball_pos

        # Trouver le joueur le plus proche du ballon
        best_tid, best_d, best_team = None, float("inf"), None
        for tid, info in players.items():
            if info["team"] not in (TEAM_A, TEAM_B):
                continue
            px, py = info["field_pos_global"]
            d = np.hypot(px - bx, py - by)
            if d < best_d:
                best_d, best_tid, best_team = d, tid, info["team"]

        # Pas de joueur proche → pas de possesseur
        if best_d > self.POSSESSION_DIST_M:
            best_tid, best_team = None, None

        event = None

        if (best_tid is not None
                and self._owner_tid is not None
                and best_tid != self._owner_tid
                and self._cooldown == 0):

            prev_team = self._owner_team
            curr_team = best_team

            if prev_team == curr_team and prev_team in (TEAM_A, TEAM_B):
                # ── PASS ─────────────────────────────────────────
                ev = {
                    "type"      : "pass",
                    "from_tid"  : self._owner_tid,
                    "to_tid"    : best_tid,
                    "team"      : prev_team,
                    "frame"     : frame_idx,
                    "ball_x"    : round(bx, 2),
                    "ball_y"    : round(by, 2),
                }
                self.passes.append(ev)
                self.pass_network[(self._owner_tid, best_tid)] += 1
                self.pass_count[prev_team] = self.pass_count.get(prev_team, 0) + 1
                event = ev

            elif prev_team != curr_team and curr_team in (TEAM_A, TEAM_B):
                # ── INTERCEPTION ─────────────────────────────────
                ev = {
                    "type"      : "interception",
                    "from_tid"  : self._owner_tid,
                    "by_tid"    : best_tid,
                    "team"      : curr_team,
                    "frame"     : frame_idx,
                    "ball_x"    : round(bx, 2),
                    "ball_y"    : round(by, 2),
                }
                self.interceptions.append(ev)
                event = ev

            self._cooldown = self.MIN_FRAMES_BETWEEN

        self._owner_tid  = best_tid
        self._owner_team = best_team
        return event

    def get_owner(self):
        return self._owner_tid, self._owner_team

    def summary(self) -> dict:
        return {
            "passes_team_a"        : self.pass_count.get(TEAM_A, 0),
            "passes_team_b"        : self.pass_count.get(TEAM_B, 0),
            "interceptions_total"  : len(self.interceptions),
            "pass_network_links"   : len(self.pass_network),
        }


# =============================================================================
# 2. SHOT DETECTOR (corrigé)
# =============================================================================

class ShotDetector:
    """
    Détecte les tirs vers le but.

    Logique :
      - Fenêtre glissante sur les N dernières positions du ballon.
      - Vitesse estimée = déplacement entre positions.
      - Tir validé si :
          * vitesse > seuil (balle rapide)
          * vitesse < seuil de plausibilité physique (anti faux-positifs
            dus à un saut de tracking après perte du ballon)
          * direction vers un but (x → 0 ou x → FW)
          * balle dans zone de tir (< 35m du but)
          * un possesseur d'équipe fiable est connu (sinon team=None
            polluerait les stats)
    """

    SHOT_SPEED_M_PER_S   = 8.0    # vitesse minimale ballon pour tir (~29 km/h)
    MAX_PLAUSIBLE_SPEED  = 40.0   # vitesse max plausible (~144 km/h) -> au-delà = bug de tracking
    SHOT_ZONE_X          = 35.0   # zone de tir : < 35m du but
    GOAL_Y_MIN           = (FH - 7.32) / 2
    GOAL_Y_MAX           = (FH + 7.32) / 2
    COOLDOWN_FRAMES      = 20

    def __init__(self, eff_fps: float = 12.5):
        self._ball_hist : deque = deque(maxlen=6)
        self._eff_fps   = eff_fps
        self._cooldown  = 0
        self.shots      : list = []

    def update(self, ball_pos, possessing_team: str,
               possessing_tid, frame_idx: int) -> Optional[dict]:
        if self._cooldown > 0:
            self._cooldown -= 1

        if ball_pos is None:
            self._ball_hist.clear()
            return None

        self._ball_hist.append(ball_pos)

        if len(self._ball_hist) < 3 or self._cooldown > 0:
            return None

        bx, by = ball_pos
        # Vitesse estimée sur les 3 dernières positions
        dx = bx - self._ball_hist[-3][0]
        dy = by - self._ball_hist[-3][1]
        dist_m = np.hypot(dx, dy)
        dt     = 3.0 / self._eff_fps
        speed  = dist_m / dt    # m/s

        # ── Garde-fou physique ──────────────────────────────────
        # Si le ballon "saute" (ex: perdu pendant 15 frames puis retrouvé
        # à 30m, ou ré-identifié sur un autre objet), la vitesse calculée
        # explose (ex: 209 m/s = 755 km/h). On purge l'historique et on
        # ignore ce point plutôt que de générer un faux tir.
        if speed > self.MAX_PLAUSIBLE_SPEED:
            self._ball_hist.clear()
            self._ball_hist.append(ball_pos)
            return None

        if speed < self.SHOT_SPEED_M_PER_S:
            return None

        # ── Garde-fou équipe ────────────────────────────────────
        # Sans possesseur fiable, on ne peut pas attribuer le tir à une
        # équipe -> on préfère ne rien enregistrer que de polluer les
        # stats avec team=None.
        if possessing_team not in (TEAM_A, TEAM_B):
            return None

        # Direction : vers but gauche (x→0) ou droit (x→FW)
        toward_left  = dx < -1.0 and bx < self.SHOT_ZONE_X
        toward_right = dx >  1.0 and bx > FW - self.SHOT_ZONE_X

        if not (toward_left or toward_right):
            return None

        ev = {
            "type"           : "shot",
            "tid"            : possessing_tid,
            "team"           : possessing_team,
            "frame"          : frame_idx,
            "ball_x"         : round(bx, 2),
            "ball_y"         : round(by, 2),
            "speed_m_s"      : round(speed, 2),
            "on_target"      : self.GOAL_Y_MIN <= by <= self.GOAL_Y_MAX,
        }
        self.shots.append(ev)
        self._cooldown = self.COOLDOWN_FRAMES
        return ev

    def summary(self) -> dict:
        shots_a   = [s for s in self.shots if s["team"] == TEAM_A]
        shots_b   = [s for s in self.shots if s["team"] == TEAM_B]
        on_a      = sum(1 for s in shots_a if s["on_target"])
        on_b      = sum(1 for s in shots_b if s["on_target"])
        return {
            "shots_team_a"    : len(shots_a),
            "shots_team_b"    : len(shots_b),
            "on_target_team_a": on_a,
            "on_target_team_b": on_b,
        }


# =============================================================================
# 3. TACTICAL OVERLAY — Visualisation sur frame
# =============================================================================

class TacticalOverlay:
    """
    Dessine sur la frame vidéo :
      - Lignes entre joueurs proches (réseau de passes visuel)
      - Convex Hull par équipe
      - Ligne défensive
      - Triangles tactiques
      - Voronoi (optionnel, coûteux)
    """

    PROXIMITY_PX       = 150
    ALPHA_HULL         = 0.15
    ALPHA_LINKS        = 0.55

    def __init__(self):
        self._overlay_cache = None

    def draw(self, frame: np.ndarray,
             tracked_players: list,
             ball_pos_px=None,
             draw_links   : bool = True,
             draw_hull    : bool = True,
             draw_def_line: bool = True,
             draw_triangles: bool = False,
             draw_voronoi : bool = False) -> np.ndarray:
        overlay = frame.copy()

        team_players = {
            TEAM_A: [p for p in tracked_players if p["team"] == TEAM_A],
            TEAM_B: [p for p in tracked_players if p["team"] == TEAM_B],
        }

        for team, players in team_players.items():
            if len(players) < 2:
                continue

            color = players[0]["team_color"]

            if draw_links:
                self._draw_proximity_links(overlay, players, color)

            if draw_hull and len(players) >= 3:
                self._draw_convex_hull(overlay, players, color)

            if draw_def_line and len(players) >= 2:
                self._draw_defensive_line(overlay, players, color, team)

            if draw_triangles and len(players) >= 3:
                self._draw_tactical_triangles(overlay, players, color)

        if draw_voronoi and len(tracked_players) >= 4:
            self._draw_voronoi(overlay, tracked_players)

        cv2.addWeighted(overlay, self.ALPHA_LINKS,
                        frame, 1 - self.ALPHA_LINKS, 0, frame)
        return frame

    def _draw_proximity_links(self, img, players, color):
        pts = [p["foot_point"] for p in players]
        n   = len(pts)
        for i in range(n):
            for j in range(i+1, n):
                x1, y1 = pts[i]
                x2, y2 = pts[j]
                d = np.hypot(x2-x1, y2-y1)
                if d < self.PROXIMITY_PX:
                    thickness = max(1, int(2 * (1 - d / self.PROXIMITY_PX)))
                    cv2.line(img, (x1,y1), (x2,y2), color, thickness)

    def _draw_convex_hull(self, img, players, color):
        pts = np.array([p["foot_point"] for p in players], dtype=np.int32)
        hull = cv2.convexHull(pts)
        mask = np.zeros(img.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [hull], color)
        cv2.addWeighted(mask, self.ALPHA_HULL, img, 1.0, 0, img)
        cv2.polylines(img, [hull], True, color, 2)

    def _draw_defensive_line(self, img, players, color, team):
        pts = sorted(players, key=lambda p: p["foot_point"][0])
        defenders = pts[:4] if team == TEAM_A else pts[-4:]
        if len(defenders) < 2:
            return
        ys = [p["foot_point"][1] for p in defenders]
        xs = [p["foot_point"][0] for p in defenders]
        y_mid = int(np.mean(ys))
        x_min, x_max = min(xs), max(xs)
        cv2.line(img, (x_min, y_mid), (x_max, y_mid), color, 2)
        cv2.putText(img, "DEF LINE", (x_min, y_mid - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    def _draw_tactical_triangles(self, img, players, color):
        if len(players) < 3:
            return
        pts = [p["foot_point"] for p in players]
        best_trio, best_perim = None, float("inf")
        n = len(pts)
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    p1, p2, p3 = pts[i], pts[j], pts[k]
                    perim = (np.hypot(p2[0]-p1[0], p2[1]-p1[1])
                           + np.hypot(p3[0]-p2[0], p3[1]-p2[1])
                           + np.hypot(p1[0]-p3[0], p1[1]-p3[1]))
                    if perim < best_perim:
                        best_perim, best_trio = perim, (p1, p2, p3)
        if best_trio and best_perim < self.PROXIMITY_PX * 3:
            tri = np.array(list(best_trio), dtype=np.int32)
            cv2.polylines(img, [tri], True, color, 2)

    def _draw_voronoi(self, img, tracked_players):
        H, W = img.shape[:2]
        STEP = 20
        for gy in range(0, H, STEP):
            for gx in range(0, W, STEP):
                best_d     = float("inf")
                best_color = None
                for p in tracked_players:
                    if p["team"] not in (TEAM_A, TEAM_B):
                        continue
                    fx, fy = p["foot_point"]
                    d = np.hypot(gx-fx, gy-fy)
                    if d < best_d:
                        best_d     = d
                        best_color = p["team_color"]
                if best_color:
                    cv2.rectangle(img,
                                  (gx, gy), (gx+STEP, gy+STEP),
                                  best_color, -1)
        cv2.addWeighted(img, 0.12, img, 0.88, 0, img)


# =============================================================================
# 4. TEAM COMPACTNESS
# =============================================================================

class TeamCompactness:
    def compute(self, players_global: list) -> dict:
        if len(players_global) < 2:
            return {"width": 0, "depth": 0, "area": 0}
        pts = np.array(players_global, dtype=np.float32)
        width = float(pts[:,0].max() - pts[:,0].min())
        depth = float(pts[:,1].max() - pts[:,1].min())
        area  = 0.0
        if len(pts) >= 3:
            hull_idx = cv2.convexHull(pts.reshape(-1,1,2), returnPoints=False)
            hull_pts = pts[[h[0] for h in hull_idx]]
            area = float(cv2.contourArea(hull_pts.reshape(-1,1,2).astype(np.float32)))
        return {"width": round(width,1), "depth": round(depth,1), "area": round(area,1)}


# =============================================================================
# 5. PASS NETWORK MINIMAP
# =============================================================================

def draw_pass_network_on_minimap(minimap: np.ndarray,
                                 pass_network: dict,
                                 player_last_pos: dict,
                                 minimap_w: int, minimap_h: int) -> np.ndarray:
    if not pass_network or not player_last_pos:
        return minimap

    max_count = max(pass_network.values()) if pass_network else 1

    def m2p(xm, ym):
        px = int(np.clip(xm / FW * minimap_w, 0, minimap_w-1))
        py = int(np.clip(ym / FH * minimap_h, 0, minimap_h-1))
        return px, py

    for (from_tid, to_tid), count in pass_network.items():
        if from_tid not in player_last_pos or to_tid not in player_last_pos:
            continue
        p1 = m2p(*player_last_pos[from_tid])
        p2 = m2p(*player_last_pos[to_tid])
        thickness = max(1, int(4 * count / max_count))
        alpha_col = int(100 + 155 * count / max_count)
        cv2.line(minimap, p1, p2, (alpha_col, alpha_col, 0), thickness)

    return minimap


# =============================================================================
# 6. SHOT MAP — Export image
# =============================================================================

def export_shot_map(shots: list, output_path: str):
    W, H = 600, 400
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:] = (34, 120, 54)

    cv2.rectangle(img, (0,0), (W-1,H-1), (255,255,255), 2)
    cv2.line(img, (W//2,0), (W//2,H), (255,255,255), 1)

    gy1 = int((FH-7.32)/2 / FH * H)
    gy2 = int((FH+7.32)/2 / FH * H)
    cv2.rectangle(img, (0,gy1), (20,gy2), (200,200,200), 2)
    cv2.rectangle(img, (W-20,gy1), (W-1,gy2), (200,200,200), 2)

    for shot in shots:
        sx = int(np.clip(shot["ball_x"] / FW * W, 0, W-1))
        sy = int(np.clip(shot["ball_y"] / FH * H, 0, H-1))
        color_a = (255, 80,  20)
        color_b = (20,  80, 255)
        col = color_a if shot["team"] == TEAM_A else color_b
        radius = 10 if shot.get("on_target") else 7
        cv2.circle(img, (sx, sy), radius, col, -1)
        if shot.get("on_target"):
            cv2.circle(img, (sx, sy), radius+3, (255,255,255), 1)

    cv2.putText(img, "SHOT MAP", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    cv2.imwrite(output_path, img)
    print(f"[SHOT MAP] Exportée → {output_path}")