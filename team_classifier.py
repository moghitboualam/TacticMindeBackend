# ============================================================
# team_classifier.py — v5 FIXED
#
# FIXES vs v4 :
#   - _keep_mask moins agressif (gazon vert uniquement, garde gris/blanc)
#   - Seuil outlier par défaut relevé à 3.5σ (moins de faux SPECIAL)
#   - calibration_frames par défaut à 150 (plus robuste)
#   - Fallback : si pixels insuffisants, on prend TOUS les pixels BGR
#   - Vote étendu à 30 frames pour stabiliser l'assignation
#   - Log détaillé du ratio team_a / team_b / special / unknown
# ============================================================

import cv2
import numpy as np
from sklearn.cluster import KMeans
from collections import defaultdict, Counter
from typing import Optional, Tuple

TEAM_A  = "team_a"
TEAM_B  = "team_b"
SPECIAL = "special"   # gardien + arbitre → cadre ORANGE
UNKNOWN = "unknown"

# Couleur cadre ORANGE pour SPECIAL
SPECIAL_BGR = (0, 140, 255)

# ── Plage HSV du gazon à EXCLURE ──────────────────────────────
# FIX : on n'exclut QUE le vert clair/moyen du gazon.
#       On ne filtre PLUS les pixels gris/blancs (maillots blancs inclus).
_GH1, _GH2 = 35, 85    # teinte verte stricte
_GS_MIN     = 50        # saturation élevée = vraiment vert gazon
_DARK_V     = 30        # seuil sombre très bas (évite de perdre maillots foncés)


def _keep_mask(pixels_hsv: np.ndarray) -> np.ndarray:
    """
    True = pixel à GARDER (maillot), False = gazon ou trop sombre.
    FIX v5 : on ne filtre plus les pixels gris/blancs (s < _GREY_S).
    Les maillots blancs, gris, noirs étaient perdus en v4.
    """
    h = pixels_hsv[:, 0]
    s = pixels_hsv[:, 1]
    v = pixels_hsv[:, 2]
    gazon  = (h >= _GH1) & (h <= _GH2) & (s >= _GS_MIN)
    sombre = v < _DARK_V
    return ~gazon & ~sombre


def get_torso_pixels(frame: np.ndarray,
                     x1: int, y1: int,
                     x2: int, y2: int) -> Optional[np.ndarray]:
    """
    Extrait les pixels HSV du torse (20%-55% hauteur bbox).
    Rogne 20% sur les côtés.
    FIX v5 : seuil minimal abaissé à 4 pixels (était 8).
    Retourne array (N, 3) en HSV float32 ou None.
    """
    h_box, w_box = y2 - y1, x2 - x1
    if h_box < 25 or w_box < 12:   # FIX: était 30/15, trop strict
        return None

    mx   = int(w_box * 0.20)
    px1  = max(0, x1 + mx)
    px2  = min(frame.shape[1] - 1, x2 - mx)
    py1  = max(0, y1 + int(h_box * 0.20))
    py2  = min(frame.shape[0] - 1, y1 + int(h_box * 0.55))

    if py2 <= py1 or px2 <= px1:
        return None

    patch = frame[py1:py2, px1:px2]
    if patch.size == 0:
        return None

    patch = cv2.resize(patch, (24, 16), interpolation=cv2.INTER_AREA)
    hsv   = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    pix   = hsv.reshape(-1, 3).astype(np.float32)
    mask  = _keep_mask(pix)
    filtered = pix[mask]

    # FIX v5 : fallback si trop peu de pixels après filtre
    if len(filtered) < 4:
        return pix if len(pix) >= 4 else None   # on prend tout plutôt que rien

    return filtered


def median_color(pixels: np.ndarray) -> np.ndarray:
    """Médiane HSV d'un array (N,3)."""
    return np.median(pixels, axis=0)


def hsv_to_bgr(vec: np.ndarray) -> Tuple[int, int, int]:
    px  = np.array([[[int(vec[0]), int(vec[1]), int(vec[2])]]], dtype=np.uint8)
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


# ============================================================
class TeamClassifier:
    """
    Phase 1 (0→calib_frames) : collecte les médians HSV par joueur.
    Phase 2 (calibration)    : KMeans k=2 → centres Équipe A et B.
                               Outliers → SPECIAL (gardien/arbitre).
    Phase 3 (temps réel)     : classification + vote 30 frames.

    FIX v5 :
      - calibration_frames = 150 par défaut (était 90)
      - outlier_sigma      = 3.5 par défaut (était 2.5) → moins de faux SPECIAL
      - vote sur 30 frames (était 20) → assignation plus stable
      - stats de classification loggées toutes les 300 frames
    """

    def __init__(self,
                 calibration_frames: int = 150,   # FIX: était 90
                 outlier_sigma: float = 3.5):      # FIX: était 2.5
        self.calib_frames   = calibration_frames
        self.outlier_sigma  = outlier_sigma

        # Phase 1
        self._buf: dict = defaultdict(list)
        self._done      = False
        self._fcount    = 0

        # Phase 2
        self._centers: Optional[np.ndarray] = None
        self._thresh: float = 1e9
        self._c2team: dict  = {}

        # Couleurs BGR vraies
        self._bgr_team_a: Tuple = (255, 80, 20)
        self._bgr_team_b: Tuple = (20, 130, 255)

        # Phase 3 — FIX: vote sur 30 frames
        self._hist: dict    = defaultdict(list)
        self._cur:  dict    = {}
        self._HLEN          = 30   # FIX: était 20

        # Stats pour log
        self._stat_counter  = 0
        self._LOG_EVERY     = 300

    # ── API publique ──────────────────────────────────────────

    def update(self, frame: np.ndarray,
               tid: int,
               x1: int, y1: int, x2: int, y2: int) -> str:

        pixels = get_torso_pixels(frame, x1, y1, x2, y2)
        if pixels is None:
            # FIX: renvoie la dernière assignation connue plutôt que UNKNOWN
            return self._cur.get(tid, UNKNOWN)

        med = median_color(pixels)

        # Phase 1 : collecte
        if not self._done:
            self._buf[tid].append(med)
            return self._cur.get(tid, UNKNOWN)   # FIX: garde assignation précalibre

        # Phase 3 : classification temps réel
        lbl = self._classify(med)
        h   = self._hist[tid]
        h.append(lbl)
        if len(h) > self._HLEN:
            h.pop(0)
        best = Counter(h).most_common(1)[0][0]
        self._cur[tid] = best
        return best

    def end_frame(self):
        self._fcount += 1
        if not self._done and self._fcount >= self.calib_frames:
            self._calibrate()

        # Log stats toutes les LOG_EVERY frames
        if self._done:
            self._stat_counter += 1
            if self._stat_counter % self._LOG_EVERY == 0:
                self._log_stats()

    def get_team(self, tid: int) -> str:
        return self._cur.get(tid, UNKNOWN)

    def get_box_color(self, tid: int) -> Tuple[int, int, int]:
        t = self.get_team(tid)
        if t == TEAM_A:
            return self._bgr_team_a
        if t == TEAM_B:
            return self._bgr_team_b
        if t == SPECIAL:
            return SPECIAL_BGR
        return (150, 150, 150)

    def is_calibrated(self) -> bool:
        return self._done

    def get_team_colors(self) -> dict:
        return {
            TEAM_A:  self._bgr_team_a,
            TEAM_B:  self._bgr_team_b,
            SPECIAL: SPECIAL_BGR,
        }

    # ── Calibration ───────────────────────────────────────────

    def _calibrate(self):
        reps, tids = [], []
        for tid, lst in self._buf.items():
            if len(lst) >= 3:   # FIX: était 4, abaissé à 3
                half = max(1, len(lst) // 2)
                pool = lst[:half] + lst[half:] * 2
                reps.append(np.median(pool, axis=0))
                tids.append(tid)

        if len(reps) < 4:
            self.calib_frames += 30
            print(f"[TeamCLF] Seulement {len(reps)} joueurs valides — report +30 frames.")
            return

        X = np.array(reps, dtype=np.float32)

        # KMeans k=2 — 10 seeds, meilleure inertie
        best_km, best_inertia = None, float("inf")
        for seed in range(10):
            km = KMeans(n_clusters=2, n_init=1, max_iter=500, random_state=seed)
            km.fit(X)
            if km.inertia_ < best_inertia:
                best_inertia, best_km = km.inertia_, km

        km = best_km
        self._centers = km.cluster_centers_

        # Seuil outlier
        dists = np.array([
            np.linalg.norm(X[i] - self._centers[km.labels_[i]])
            for i in range(len(X))
        ])
        mu, sigma = dists.mean(), dists.std()
        self._thresh = mu + self.outlier_sigma * sigma

        # Labellisation clusters : hue plus faible = TEAM_A
        h0, h1 = self._centers[0][0], self._centers[1][0]
        if h0 <= h1:
            self._c2team = {0: TEAM_A, 1: TEAM_B}
        else:
            self._c2team = {0: TEAM_B, 1: TEAM_A}

        # Couleurs BGR vraies
        for ci, tm in self._c2team.items():
            bgr = hsv_to_bgr(self._centers[ci])
            if tm == TEAM_A:
                self._bgr_team_a = bgr
            else:
                self._bgr_team_b = bgr

        self._done = True

        # Pré-assigner joueurs collectés
        n_special = 0
        for i, tid in enumerate(tids):
            if dists[i] > self._thresh:
                lbl = SPECIAL
                n_special += 1
            else:
                lbl = self._c2team[km.labels_[i]]
            self._cur[tid] = lbl
            self._hist[tid] = [lbl] * self._HLEN

        print(f"\n[TeamCLF] ✓ Calibration OK — {len(reps)} joueurs")
        for ci, tm in self._c2team.items():
            h, s, v = self._centers[ci]
            bgr = self._bgr_team_a if tm == TEAM_A else self._bgr_team_b
            print(f"  {tm}  H={h:.1f} S={s:.1f} V={v:.1f}  BGR={bgr}")
        print(f"  SPECIAL (GK/arb) = {n_special}   seuil={self._thresh:.2f}")
        print(f"  outlier_sigma={self.outlier_sigma}  mu={mu:.2f}  σ={sigma:.2f}\n")

    # ── Classify ──────────────────────────────────────────────

    def _classify(self, med: np.ndarray) -> str:
        if self._centers is None:
            return UNKNOWN
        d0 = np.linalg.norm(med - self._centers[0])
        d1 = np.linalg.norm(med - self._centers[1])
        best_d  = min(d0, d1)
        best_ci = 0 if d0 < d1 else 1
        if best_d > self._thresh:
            return SPECIAL
        return self._c2team[best_ci]

    # ── Log stats ─────────────────────────────────────────────

    def _log_stats(self):
        if not self._cur:
            return
        counts = Counter(self._cur.values())
        total  = sum(counts.values())
        lines  = []
        for lbl in [TEAM_A, TEAM_B, SPECIAL, UNKNOWN]:
            n   = counts.get(lbl, 0)
            pct = 100 * n / total if total else 0
            lines.append(f"{lbl}={n}({pct:.0f}%)")
        print(f"[TeamCLF] Stats joueurs actifs : {' | '.join(lines)}")