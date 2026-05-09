"""
=============================================================================
field_boundary_patch.py
Filtrage hors-terrain + Ballon hors jeu + PlayerTracker + filter_ghost_tracks
=============================================================================
AUCUN import depuis homography.py ici (evite la circularite)
=============================================================================
"""

import cv2
import numpy as np

# =============================================================================
# CONSTANTES TERRAIN
# =============================================================================
FIELD_W = 105.0
FIELD_H = 68.0
BOX_W   = 40.5
BOX_H   = 16.5
HALF_W  = 52.5

CALIBRATION_CONFIGS = {
    1: {"nom": "Terrain complet",            "field_w": FIELD_W, "field_h": FIELD_H},
    2: {"nom": "Surface reparation gauche",  "field_w": BOX_W,   "field_h": BOX_H },
    3: {"nom": "Surface reparation droite",  "field_w": BOX_W,   "field_h": BOX_H },
    4: {"nom": "Demi-terrain",               "field_w": HALF_W,  "field_h": FIELD_H},
    5: {"nom": "Personnalise",               "field_w": FIELD_W, "field_h": FIELD_H},
}

FIELD_MARGIN = 2.0   # metres de tolerance hors-ligne


# =============================================================================
# 1. CONVERSION IMAGE → TERRAIN AVEC VALIDATION
# =============================================================================

def image_to_field(point: tuple,
                   H: np.ndarray,
                   calibration_type: int = 1,
                   strict: bool = True):
    """
    Convertit (px, py) image en (x_m, y_m) terrain.
    Retourne None si hors-terrain quand strict=True.
    """
    if H is None:
        return None
    try:
        p = np.array([point[0], point[1], 1.0], dtype=np.float64)
        result = H @ p
        if abs(result[2]) < 1e-8:
            return None
        x = result[0] / result[2]
        y = result[1] / result[2]
    except Exception:
        return None

    if strict:
        cfg = CALIBRATION_CONFIGS.get(calibration_type, CALIBRATION_CONFIGS[1])
        fw  = cfg["field_w"]
        fh  = cfg["field_h"]
        m   = FIELD_MARGIN
        if not (-m <= x <= fw + m and -m <= y <= fh + m):
            return None

    return (float(x), float(y))


# =============================================================================
# 2. BALLSTATETRACKER
# =============================================================================

class BallStateTracker:
    """
    Suit l'etat du ballon : en jeu / hors jeu.
    Lissage temporel pour eviter les faux-positifs.
    """
    CONFIRM_FRAMES = 5

    def __init__(self, calibration_type: int = 1):
        self.calibration_type = calibration_type
        cfg      = CALIBRATION_CONFIGS.get(calibration_type, CALIBRATION_CONFIGS[1])
        self.fw  = cfg["field_w"]
        self.fh  = cfg["field_h"]

        self._out_counter    = 0
        self._in_counter     = 0
        self.is_in_play      = True
        self.ball_field_pos  = None
        self._pos_history    = []
        self._history_size   = 8

    def update(self, ball_image_point, H: np.ndarray) -> bool:
        if ball_image_point is None:
            self._out_counter += 1
            if self._out_counter >= self.CONFIRM_FRAMES * 2:
                self.is_in_play = False
            self.ball_field_pos = None
            return self.is_in_play

        raw = image_to_field(ball_image_point, H,
                             self.calibration_type, strict=False)
        if raw is None:
            self.is_in_play = False
            self.ball_field_pos = None
            return False

        x, y = raw
        self._pos_history.append((x, y))
        if len(self._pos_history) > self._history_size:
            self._pos_history.pop(0)
        x_s = float(np.mean([p[0] for p in self._pos_history]))
        y_s = float(np.mean([p[1] for p in self._pos_history]))
        self.ball_field_pos = (x_s, y_s)

        m = FIELD_MARGIN
        in_field = (-m <= x_s <= self.fw + m and -m <= y_s <= self.fh + m)

        if in_field:
            self._in_counter  += 1
            self._out_counter  = 0
            if self._in_counter >= 3:
                self.is_in_play = True
        else:
            self._out_counter += 1
            self._in_counter   = 0
            if self._out_counter >= self.CONFIRM_FRAMES:
                self.is_in_play = False

        return self.is_in_play

    @property
    def status_label(self) -> str:
        if self.ball_field_pos is None:
            return "Ballon: non detecte"
        if not self.is_in_play:
            return f"HORS JEU ({self._get_out_side(*self.ball_field_pos)})"
        return "En jeu"

    def _get_out_side(self, x: float, y: float) -> str:
        out = []
        if x < 0:          out.append("but gauche")
        elif x > self.fw:  out.append("but droite")
        if y < 0:          out.append("touche haut")
        elif y > self.fh:  out.append("touche bas")
        return " + ".join(out) if out else "hors limites"


# =============================================================================
# 3. PLAYERTRACKER
# =============================================================================

class PlayerTracker:
    """
    Historique position/vitesse/distance d'un joueur.
    Double filtre : hors-terrain + saut impossible.
    """
    VITESSE_MAX_KMH  = 35.0
    FRAMES_WARMUP    = 8
    SAUT_MAX_M       = 4.0
    MIN_FRAMES_VALID = 10

    def __init__(self, player_id: int, fps: float, calibration_type: int = 1):
        self.id                 = player_id
        self.fps                = max(fps, 1.0)
        self.calibration_type   = calibration_type
        cfg                     = CALIBRATION_CONFIGS.get(calibration_type,
                                                          CALIBRATION_CONFIGS[1])
        self.fw                 = cfg["field_w"]
        self.fh                 = cfg["field_h"]

        self.positions          = []
        self.speeds             = []
        self.distance           = 0.0
        self.frame_count        = 0
        self.valid_frame_count  = 0
        self.out_of_field_count = 0

    def is_valid_track(self) -> bool:
        return self.valid_frame_count >= self.MIN_FRAMES_VALID

    def update(self, field_pos) -> float:
        """
        Met a jour la position.
        Retourne la vitesse km/h (0.0 si ignoree).
        """
        self.frame_count += 1

        if field_pos is not None:
            x, y = field_pos
            m = FIELD_MARGIN
            if not (-m <= x <= self.fw + m and -m <= y <= self.fh + m):
                self.out_of_field_count += 1
                field_pos = None

        if field_pos is None:
            return 0.0

        if self.frame_count <= self.FRAMES_WARMUP:
            self.positions.append(field_pos)
            self.valid_frame_count += 1
            return 0.0

        self.valid_frame_count += 1

        if len(self.positions) == 0:
            self.positions.append(field_pos)
            return 0.0

        prev = self.positions[-1]
        dist = np.hypot(field_pos[0] - prev[0], field_pos[1] - prev[1])

        if dist > self.SAUT_MAX_M:
            # Position quand meme stockee pour ne pas perdre le suivi
            self.positions.append(field_pos)
            return 0.0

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

    @property
    def max_speed(self) -> float:
        return float(np.max(self.speeds)) if self.speeds else 0.0

    def sprint_count(self, threshold_kmh: float = 25.0) -> int:
        return sum(1 for s in self.speeds if s > threshold_kmh)

    def to_dict(self) -> dict:
        return {
            "player_id":        self.id,
            "distance_total_m": round(self.distance, 2),
            "speed_avg_kmh":    round(self.avg_speed, 2),
            "speed_max_kmh":    round(self.max_speed, 2),
            "sprints":          self.sprint_count(),
            "valid_frames":     self.valid_frame_count,
            "out_of_field":     self.out_of_field_count,
            "is_valid_track":   self.is_valid_track(),
        }


# =============================================================================
# 4. NETTOYAGE TRACKS FANTOMES
# =============================================================================

def filter_ghost_tracks(trackers: dict,
                        min_frames: int = 10,
                        min_distance_m: float = 1.0) -> dict:
    """
    Supprime les tracks fantomes.
    Compatible avec PlayerTracker ET avec tout autre objet
    (dans ce cas le track est conserve tel quel).
    """
    filtered = {}
    removed  = 0

    for pid, tracker in trackers.items():
        if not isinstance(tracker, PlayerTracker):
            # Pas un PlayerTracker : on conserve sans filtrer
            filtered[pid] = tracker
            continue

        if tracker.valid_frame_count < min_frames:
            removed += 1
            continue
        if tracker.distance < min_distance_m:
            removed += 1
            continue
        total = tracker.valid_frame_count + tracker.out_of_field_count
        if total > 0 and tracker.out_of_field_count / total > 0.7:
            removed += 1
            continue
        filtered[pid] = tracker

    if removed > 0:
        print(f"  [CLEAN] {removed} tracks fantomes supprimes "
              f"({len(filtered)} valides conserves)")
    return filtered


# =============================================================================
# 5. AFFICHAGE ETAT BALLON
# =============================================================================

def draw_ball_status(frame: np.ndarray,
                     ball_tracker: BallStateTracker) -> np.ndarray:
    label = ball_tracker.status_label
    color = (0, 255, 0) if ball_tracker.is_in_play else (0, 0, 255)

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 35), (340, 65), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, label, (12, 57),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    if not ball_tracker.is_in_play:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 5), (0, 0, 255), -1)

    return frame