# ============================================================
# telemetry_filter.py  — v2 (bugs de vitesse corrigés)
#
# CORRECTIONS vs v1 :
#   Bug 1 : Point de référence → centroïde (cx, cy_centre) au lieu de y2
#   Bug 2 : Δt corrigé → smooth_window / fps au lieu de 1 / fps
#   Bug 3 : Deadzone augmentée + EMA sur la vitesse finale
# ============================================================

import math
from collections import deque

try:
    from scipy.signal import savgol_filter
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False


class TelemetryFilter:
    """
    Filtre de télémétrie pour joueurs tracés par homographie.

    Entrée  : coordonnées (xm, ym) en mètres issues de perspectiveTransform,
              calculées depuis le CENTROÏDE de la bounding box (pas y2).
    Sortie  : position lissée, vitesse cohérente (km/h), distance cumulée (m).

    Corrections v2
    --------------
    Bug 1 — cy_centre au lieu de y2 : le centroïde vertical (y1+y2)/2 est
            beaucoup plus stable que le bas de box qui varie avec la détection.
    Bug 2 — Δt = smooth_window / fps : Savitzky-Golay retourne une position
            moyennée sur smooth_window frames. Le vrai Δt entre la position
            lissée courante et la précédente est donc smooth_window / fps,
            pas 1 / fps. Utiliser 1/fps surestime la vitesse d'un facteur N.
    Bug 3 — deadzone >= 0.40m + EMA vitesse : l'amplification homographique
            dépasse 0.15m facilement. On monte à 0.40m et on lisse avec EMA.
    """

    def __init__(
        self,
        fps: float,
        warmup_frames: int   = 15,
        smooth_window: int   = 7,
        use_savgol: bool     = True,
        savgol_poly: int     = 2,
        max_speed_kmh: float = 37.0,
        deadzone_m: float    = 0.40,
        ema_alpha: float     = 0.40,
    ):
        self.fps           = fps
        self.warmup_frames = warmup_frames
        self.smooth_window = smooth_window if smooth_window % 2 == 1 else smooth_window + 1
        self.use_savgol    = use_savgol and _SCIPY_AVAILABLE
        self.savgol_poly   = savgol_poly
        self.max_speed_kmh = max_speed_kmh
        self.deadzone_m    = deadzone_m
        self.ema_alpha     = ema_alpha

        # FIX Bug 2 : Δt réel = smooth_window / fps
        self._dt_sec = self.smooth_window / fps

        self._buf_x:      dict = {}
        self._buf_y:      dict = {}
        self._age:        dict = {}
        self._last_pos:   dict = {}
        self._last_speed: dict = {}
        self._ema_speed:  dict = {}
        self._total_dist: dict = {}

    def update(self, track_id: int, xm: float, ym: float) -> dict:
        self._init_track(track_id)

        self._buf_x[track_id].append(xm)
        self._buf_y[track_id].append(ym)
        self._age[track_id] += 1
        age = self._age[track_id]

        smooth_x, smooth_y = self._smooth(track_id)

        # Cold Start guard
        if age <= self.warmup_frames:
            self._last_pos[track_id] = (smooth_x, smooth_y)
            return {"smooth_x": smooth_x, "smooth_y": smooth_y,
                    "speed_kmh": 0.0, "distance_m": 0.0, "is_warmup": True}

        x_prev, y_prev = self._last_pos[track_id]
        step_m = math.hypot(smooth_x - x_prev, smooth_y - y_prev)

        # Deadzone
        if step_m < self.deadzone_m:
            step_m = 0.0
        else:
            self._last_pos[track_id] = (smooth_x, smooth_y)

        # FIX Bug 2 : division par dt_sec (smooth_window/fps) et non 1/fps
        raw_speed_kmh = (step_m / self._dt_sec) * 3.6

        # Guard biomécanique
        if raw_speed_kmh > self.max_speed_kmh:
            valid_speed = self._last_speed[track_id]
        else:
            valid_speed = raw_speed_kmh
            self._last_speed[track_id] = valid_speed
            self._total_dist[track_id] += step_m

        # EMA sur la vitesse (FIX Bug 3 complément)
        prev_ema = self._ema_speed[track_id]
        ema_speed = valid_speed if prev_ema == 0.0 and valid_speed > 0.0 \
                    else self.ema_alpha * valid_speed + (1.0 - self.ema_alpha) * prev_ema
        self._ema_speed[track_id] = ema_speed

        return {
            "smooth_x":   smooth_x,
            "smooth_y":   smooth_y,
            "speed_kmh":  round(ema_speed, 2),
            "distance_m": round(self._total_dist[track_id], 2),
            "is_warmup":  False,
        }

    def reset(self, track_id: int) -> None:
        for store in (self._buf_x, self._buf_y, self._age,
                      self._last_pos, self._last_speed,
                      self._ema_speed, self._total_dist):
            store.pop(track_id, None)

    def reset_all(self) -> None:
        for store in (self._buf_x, self._buf_y, self._age,
                      self._last_pos, self._last_speed,
                      self._ema_speed, self._total_dist):
            store.clear()

    def total_distance(self, track_id: int) -> float:
        return self._total_dist.get(track_id, 0.0)

    def known_ids(self) -> list:
        return list(self._age.keys())

    def _init_track(self, track_id: int) -> None:
        if track_id not in self._age:
            self._buf_x[track_id]      = deque(maxlen=self.smooth_window)
            self._buf_y[track_id]      = deque(maxlen=self.smooth_window)
            self._age[track_id]        = 0
            self._last_pos[track_id]   = (0.0, 0.0)
            self._last_speed[track_id] = 0.0
            self._ema_speed[track_id]  = 0.0
            self._total_dist[track_id] = 0.0

    def _smooth(self, track_id: int) -> tuple:
        xs = list(self._buf_x[track_id])
        ys = list(self._buf_y[track_id])
        n  = len(xs)
        if self.use_savgol and n >= self.smooth_window:
            sx = float(savgol_filter(xs, self.smooth_window, self.savgol_poly)[-1])
            sy = float(savgol_filter(ys, self.smooth_window, self.savgol_poly)[-1])
        else:
            sx = sum(xs) / n
            sy = sum(ys) / n
        return sx, sy