# =============================================================================
# xg_pressing.py — Modules avancés manquants pour le PFA
#
# Modules :
#   1. CrossDetector      — détection des centres (passes latérales vers la surface)
#   2. xGCalculator        — Expected Goals simplifié (distance + angle au but)
#   3. PressingAnalyzer    — intensité de pressing (adversaires proches du porteur)
#   4. LineDistanceAnalyzer — distance entre ligne défensive et ligne offensive
#
# NOTE pédagogique : un vrai modèle xG (StatsBomb/Opta) est entraîné par
# régression logistique sur des milliers de tirs réels (distance, angle,
# partie du corps, type d'action, pression défensive...). Ici on implémente
# un xG "géométrique" simplifié — basé uniquement sur distance et angle au
# but — qui donne un ordre de grandeur raisonnable pour un PFA, mais n'a
# pas la précision d'un modèle statistique entraîné sur des données réelles.
# C'est suffisant pour illustrer le concept et comparer des tirs entre eux,
# pas pour une vraie évaluation de performance professionnelle.
# =============================================================================

import numpy as np
from collections import defaultdict, deque
from typing import Optional

try:
    from homography import FIELD_W as FW, FIELD_H as FH
except ImportError:
    FW, FH = 105.0, 68.0

try:
    from team_classifier import TEAM_A, TEAM_B
except ImportError:
    TEAM_A, TEAM_B = "team_a", "team_b"


# =============================================================================
# 1. CROSS DETECTOR — Détection des centres
# =============================================================================

class CrossDetector:
    """
    Détecte les centres (crosses) : passes latérales depuis une zone proche
    de la ligne de touche vers la surface de réparation adverse.

    Critères :
      - Le ballon part d'une zone "couloir" (bande latérale du terrain,
        proche de la ligne de but, comme un côté d'attaque classique).
      - Le ballon arrive dans ou proche de la surface de réparation adverse
        (zone centrale, proche du but).
      - Déplacement latéral (delta Y) significatif en plus du déplacement
        vers le but (delta X).

    Ce détecteur s'appuie sur le buffer de positions de ShotDetector ou sur
    son propre historique du ballon — on lui passe juste ball_pos à chaque
    frame, comme pour ShotDetector.
    """

    WING_ZONE_Y_MARGIN   = 13.0   # bande latérale = moins de 13m du bord
    BOX_X_MARGIN         = 20.0   # surface de réparation élargie ~20m du but
    MIN_LATERAL_SHIFT_M  = 8.0    # déplacement latéral minimal pour un centre
    MIN_FORWARD_SHIFT_M  = 5.0    # déplacement vers le but minimal
    COOLDOWN_FRAMES      = 20
    HIST_LEN             = 8      # fenêtre d'observation (frames)

    def __init__(self, eff_fps: float = 12.5):
        self._ball_hist: deque = deque(maxlen=self.HIST_LEN)
        self._eff_fps = eff_fps
        self._cooldown = 0
        self.crosses: list = []

    def _is_wing_zone(self, y: float) -> bool:
        return y < self.WING_ZONE_Y_MARGIN or y > (FH - self.WING_ZONE_Y_MARGIN)

    def _is_box_zone(self, x: float) -> bool:
        return x < self.BOX_X_MARGIN or x > (FW - self.BOX_X_MARGIN)

    def update(self, ball_pos, possessing_team: str,
               possessing_tid, frame_idx: int) -> Optional[dict]:
        if self._cooldown > 0:
            self._cooldown -= 1

        if ball_pos is None:
            self._ball_hist.clear()
            return None

        self._ball_hist.append(ball_pos)

        if len(self._ball_hist) < self.HIST_LEN or self._cooldown > 0:
            return None

        x_start, y_start = self._ball_hist[0]
        x_end, y_end     = self._ball_hist[-1]

        dx = x_end - x_start
        dy = abs(y_end - y_start)

        # Garde-fou physique : même logique que ShotDetector, on ignore
        # les sauts de tracking improbables.
        dt = self.HIST_LEN / self._eff_fps
        dist_total = np.hypot(dx, dy)
        speed = dist_total / dt
        if speed > 40.0:
            self._ball_hist.clear()
            return None

        started_in_wing = self._is_wing_zone(y_start)
        ended_near_box  = self._is_box_zone(x_end)
        lateral_ok       = dy >= self.MIN_LATERAL_SHIFT_M
        forward_ok        = abs(dx) >= self.MIN_FORWARD_SHIFT_M

        if not (started_in_wing and ended_near_box and lateral_ok and forward_ok):
            return None

        if possessing_team not in (TEAM_A, TEAM_B):
            return None

        ev = {
            "type"       : "cross",
            "tid"        : possessing_tid,
            "team"       : possessing_team,
            "frame"      : frame_idx,
            "ball_x"     : round(x_end, 2),
            "ball_y"     : round(y_end, 2),
            "start_x"    : round(x_start, 2),
            "start_y"    : round(y_start, 2),
            "lateral_shift_m": round(dy, 2),
        }
        self.crosses.append(ev)
        self._cooldown = self.COOLDOWN_FRAMES
        self._ball_hist.clear()
        return ev

    def summary(self) -> dict:
        crosses_a = sum(1 for c in self.crosses if c["team"] == TEAM_A)
        crosses_b = sum(1 for c in self.crosses if c["team"] == TEAM_B)
        return {
            "crosses_team_a": crosses_a,
            "crosses_team_b": crosses_b,
            "crosses_total" : len(self.crosses),
        }


# =============================================================================
# 2. xG CALCULATOR — Expected Goals géométrique simplifié
# =============================================================================

class xGCalculator:
    """
    Calcule un xG simplifié pour chaque tir, basé sur :
      - la distance au but
      - l'angle de vue sur le but (largeur du but vue depuis la position du tir)

    Formule inspirée des modèles xG académiques simplifiés (pas le modèle
    propriétaire StatsBomb/Opta, qui intègre bien plus de variables comme
    le type d'assist, la pression défensive, la partie du corps, etc.)

    xG = sigmoid(a - b*distance + c*angle)
    Les coefficients ci-dessous sont des valeurs plausibles calées pour donner
    des résultats cohérents (proche de 0 loin/angle fermé, proche de 0.3-0.8
    proche du but/angle ouvert) — à calibrer avec de vraies données si besoin.
    """

    GOAL_Y_CENTER = FH / 2
    GOAL_WIDTH    = 7.32

    # Coefficients du modèle logistique simplifié
    COEF_INTERCEPT = 0.3
    COEF_DISTANCE  = 0.10   # pénalité par mètre de distance
    COEF_ANGLE     = 1.6    # bonus par radian d'angle de tir ouvert

    def __init__(self):
        self.xg_events: list = []

    def _goal_x_for_team(self, team: str) -> float:
        # Le but adverse : TEAM_A attaque vers x=FW, TEAM_B attaque vers x=0
        return FW if team == TEAM_A else 0.0

    def _shot_angle_rad(self, shot_x: float, shot_y: float, goal_x: float) -> float:
        """Angle (en radians) sous lequel le tireur voit la largeur du but."""
        post1 = (goal_x, self.GOAL_Y_CENTER - self.GOAL_WIDTH / 2)
        post2 = (goal_x, self.GOAL_Y_CENTER + self.GOAL_WIDTH / 2)

        v1 = np.array([post1[0] - shot_x, post1[1] - shot_y])
        v2 = np.array([post2[0] - shot_x, post2[1] - shot_y])

        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0

        cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        return float(np.arccos(cos_angle))

    def compute_xg(self, shot_event: dict) -> float:
        """
        shot_event : dict contenant au minimum "ball_x", "ball_y", "team".
        Retourne une probabilité xG entre 0 et 1.
        """
        team = shot_event.get("team")
        if team not in (TEAM_A, TEAM_B):
            return 0.0

        shot_x = shot_event["ball_x"]
        shot_y = shot_event["ball_y"]
        goal_x = self._goal_x_for_team(team)

        distance = float(np.hypot(goal_x - shot_x, self.GOAL_Y_CENTER - shot_y))
        angle    = self._shot_angle_rad(shot_x, shot_y, goal_x)

        z = (self.COEF_INTERCEPT
             - self.COEF_DISTANCE * distance
             + self.COEF_ANGLE * angle)
        xg = 1.0 / (1.0 + np.exp(-z))
        return float(round(xg, 3))

    def add_shot(self, shot_event: dict) -> dict:
        """Calcule et attache le xG à l'event de tir, l'enregistre, le retourne enrichi."""
        xg = self.compute_xg(shot_event)
        enriched = dict(shot_event)
        enriched["xg"] = xg
        self.xg_events.append(enriched)
        return enriched

    def summary(self) -> dict:
        xg_a = sum(e["xg"] for e in self.xg_events if e.get("team") == TEAM_A)
        xg_b = sum(e["xg"] for e in self.xg_events if e.get("team") == TEAM_B)
        return {
            "xg_team_a": round(xg_a, 2),
            "xg_team_b": round(xg_b, 2),
            "xg_per_shot": [
                {"frame": e["frame"], "team": e["team"], "xg": e["xg"]}
                for e in self.xg_events
            ],
        }


# =============================================================================
# 3. PRESSING ANALYZER
# =============================================================================

class PressingAnalyzer:
    """
    Mesure l'intensité du pressing exercé par l'équipe sans le ballon.

    Métrique simple et explicable pour un PFA :
      - PPDA-like (Passes Allowed Per Defensive Action), approché ici par :
        nombre moyen d'adversaires présents dans un rayon donné autour du
        porteur de balle, par frame de possession.
      - Plus il y a d'adversaires proches du porteur, plus le pressing est
        considéré intense.

    NOTE : un vrai PPDA se calcule sur des évènements de passes complètes
    de l'équipe qui presse, divisé par le nombre d'actions défensives
    (tacles + interceptions + fautes) dans son tiers offensif. Ici on
    utilise une approximation géométrique (densité défensive autour du
    porteur), plus simple à calculer frame par frame sans dépendre d'un
    luxe de données d'événements complet.
    """

    PRESS_RADIUS_M = 5.0   # rayon dans lequel un adversaire "presse"

    def __init__(self):
        # {team_pressing: {"frames_in_possession_against": int, "presser_count_sum": int}}
        self._stats = {
            TEAM_A: {"frames": 0, "pressers_sum": 0},
            TEAM_B: {"frames": 0, "pressers_sum": 0},
        }

    def update(self, players: list, possessing_team: Optional[str]):
        """
        players : list de dicts avec "id", "team", "field_pos_global".
        possessing_team : équipe qui a le ballon ce frame (ou None).
        """
        if possessing_team not in (TEAM_A, TEAM_B):
            return

        defending_team = TEAM_B if possessing_team == TEAM_A else TEAM_A

        attackers = [p for p in players if p["team"] == possessing_team]
        defenders = [p for p in players if p["team"] == defending_team]

        if not attackers or not defenders:
            return

        # Trouver le porteur approximatif : joueur attaquant le plus avancé
        # n'est pas fiable sans la position du ballon ; on utilise donc la
        # moyenne de pression sur TOUS les attaquants comme proxy simple
        # et robuste (évite de dépendre d'un calcul de porteur exact ici).
        total_pressers = 0
        for att in attackers:
            ax, ay = att["field_pos_global"]
            pressers = sum(
                1 for d in defenders
                if np.hypot(d["field_pos_global"][0] - ax,
                            d["field_pos_global"][1] - ay) <= self.PRESS_RADIUS_M
            )
            total_pressers += pressers

        avg_pressers = total_pressers / len(attackers)

        self._stats[defending_team]["frames"] += 1
        self._stats[defending_team]["pressers_sum"] += avg_pressers

    def summary(self) -> dict:
        result = {}
        for team in (TEAM_A, TEAM_B):
            s = self._stats[team]
            frames = s["frames"] or 1
            result[team] = round(s["pressers_sum"] / frames, 2)
        return {
            "pressing_intensity_team_a": result.get(TEAM_A, 0.0),
            "pressing_intensity_team_b": result.get(TEAM_B, 0.0),
            "note": "Moyenne d'adversaires dans un rayon de "
                    f"{self.PRESS_RADIUS_M}m autour des attaquants, "
                    "par frame où l'équipe adverse avait le ballon. "
                    "Plus haut = pressing plus intense.",
        }


# =============================================================================
# 4. LINE DISTANCE ANALYZER — Distance inter-lignes
# =============================================================================

class LineDistanceAnalyzer:
    """
    Calcule la distance entre la ligne défensive et la ligne offensive
    (= la "hauteur de bloc" de l'équipe), par frame, puis moyennée.

    Méthode :
      - Trier les joueurs (hors gardien) par position X dans le sens
        d'attaque de l'équipe.
      - Ligne défensive = position X moyenne des N joueurs les plus reculés.
      - Ligne offensive  = position X moyenne des N joueurs les plus avancés.
      - Distance inter-lignes = |ligne_offensive - ligne_défensive|.
    """

    N_DEFENDERS = 4
    N_ATTACKERS = 3

    def __init__(self):
        self._history = {TEAM_A: [], TEAM_B: []}

    def update(self, players_global: list, team: str):
        """
        players_global : list of (x, y) en mètres terrain pour cette équipe.
        """
        if len(players_global) < (self.N_DEFENDERS + 1):
            return

        xs = np.array([p[0] for p in players_global], dtype=np.float32)

        if team == TEAM_B:
            xs = FW - xs   # normaliser le sens d'attaque

        xs_sorted = np.sort(xs)
        xs_field = xs_sorted[1:]   # retirer le gardien (le plus reculé)

        if len(xs_field) < self.N_DEFENDERS:
            return

        defensive_line = float(np.mean(xs_field[:self.N_DEFENDERS]))
        n_att = min(self.N_ATTACKERS, len(xs_field))
        offensive_line = float(np.mean(xs_field[-n_att:]))

        distance = abs(offensive_line - defensive_line)
        self._history[team].append(distance)

    def summary(self) -> dict:
        result = {}
        for team in (TEAM_A, TEAM_B):
            hist = self._history[team]
            result[team] = round(float(np.mean(hist)), 1) if hist else 0.0
        return {
            "line_distance_avg_m_team_a": result.get(TEAM_A, 0.0),
            "line_distance_avg_m_team_b": result.get(TEAM_B, 0.0),
            "note": "Distance moyenne (mètres) entre la ligne défensive "
                    "(4 derniers joueurs hors GK) et la ligne offensive "
                    "(3 joueurs les plus avancés). Plus petit = bloc compact.",
        }