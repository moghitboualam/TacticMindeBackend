# ============================================================
# team_classifier.py — v4 REBUILD TOTAL
#
# APPROCHE NOUVELLE :
#   - Extraction couleur UNIQUEMENT sur la moitié supérieure du torse
#   - Suppression gazon par masque HSV strict
#   - KMeans k=2 sur TOUS les pixels collectés (pas par joueur)
#   - Gardien/arbitre = outlier via distance de Mahalanobis
#   - Couleur de rendu = vraie couleur BGR du maillot détecté
#   - Cadre ORANGE pour gardien/arbitre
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
SPECIAL_BGR = (0, 140, 255)   # orange vif BGR

# ── Plage HSV du gazon à EXCLURE ──────────────────────────────
_GH1, _GH2 = 32, 90    # teinte verte
_GS_MIN     = 35        # saturation minimale pour "vert"
_DARK_V     = 40        # valeur minimale (enlève les ombres)
_GREY_S     = 20        # saturation minimale (enlève gris/blanc neutre)


def _keep_mask(pixels_hsv: np.ndarray) -> np.ndarray:
    """True = pixel à GARDER (maillot), False = à ignorer."""
    h = pixels_hsv[:, 0]
    s = pixels_hsv[:, 1]
    v = pixels_hsv[:, 2]
    gazon  = (h >= _GH1) & (h <= _GH2) & (s >= _GS_MIN)
    sombre = v < _DARK_V
    gris   = s < _GREY_S
    return ~gazon & ~sombre & ~gris


def get_torso_pixels(frame: np.ndarray,
                     x1: int, y1: int,
                     x2: int, y2: int) -> Optional[np.ndarray]:
    """
    Extrait les pixels HSV du torse (20%-55% hauteur bbox).
    Rogne 20% sur les côtés.
    Retourne array (N, 3) en HSV float32 ou None.
    """
    h, w = y2 - y1, x2 - x1
    if h < 30 or w < 15:
        return None

    mx   = int(w * 0.20)
    px1  = max(0, x1 + mx)
    px2  = min(frame.shape[1] - 1, x2 - mx)
    py1  = max(0, y1 + int(h * 0.20))
    py2  = min(frame.shape[0] - 1, y1 + int(h * 0.55))

    if py2 <= py1 or px2 <= px1:
        return None

    patch = frame[py1:py2, px1:px2]
    if patch.size == 0:
        return None

    # Resize pour uniformiser et accélérer
    patch = cv2.resize(patch, (24, 16), interpolation=cv2.INTER_AREA)
    hsv   = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    pix   = hsv.reshape(-1, 3).astype(np.float32)
    mask  = _keep_mask(pix)
    pix   = pix[mask]
    return pix if len(pix) >= 8 else None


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
    Phase 3 (temps réel)     : classification + vote 20 frames.
    """

    def __init__(self,
                 calibration_frames: int = 90,
                 outlier_sigma: float = 2.5):
        """
        outlier_sigma : un joueur est SPECIAL si sa distance au centre
                        le plus proche > mean_dist + outlier_sigma * std_dist
        """
        self.calib_frames   = calibration_frames
        self.outlier_sigma  = outlier_sigma

        # Phase 1
        self._buf: dict = defaultdict(list)   # {tid: [median_hsv, ...]}
        self._done      = False
        self._fcount    = 0

        # Phase 2 résultats
        self._centers: Optional[np.ndarray] = None  # (2,3)
        self._thresh: float = 1e9
        self._c2team: dict  = {}    # {0: TEAM_A, 1: TEAM_B}

        # Couleurs BGR vraies reconstruites
        self._bgr_team_a: Tuple = (255, 80, 20)
        self._bgr_team_b: Tuple = (20, 130, 255)

        # Phase 3
        self._hist: dict    = defaultdict(list)
        self._cur:  dict    = {}
        self._HLEN          = 20

    # ── API publique ──────────────────────────────────────────

    def update(self, frame: np.ndarray,
               tid: int,
               x1: int, y1: int, x2: int, y2: int) -> str:

        pixels = get_torso_pixels(frame, x1, y1, x2, y2)
        if pixels is None:
            return self._cur.get(tid, UNKNOWN)

        med = median_color(pixels)

        # Phase 1 : collecte
        if not self._done:
            self._buf[tid].append(med)
            return UNKNOWN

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

    def get_team(self, tid: int) -> str:
        return self._cur.get(tid, UNKNOWN)

    def get_box_color(self, tid: int) -> Tuple[int, int, int]:
        """
        Couleur BGR pour le rectangle de bounding box :
          - TEAM_A → vraie couleur maillot A
          - TEAM_B → vraie couleur maillot B
          - SPECIAL → ORANGE
          - UNKNOWN → gris
        """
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
            if len(lst) >= 4:
                # Pondération : dernières frames x2
                half = max(1, len(lst) // 2)
                pool = lst[:half] + lst[half:] * 2
                reps.append(np.median(pool, axis=0))
                tids.append(tid)

        if len(reps) < 4:
            self.calib_frames += 30
            print(f"[TeamCLF] Seulement {len(reps)} joueurs — report +30 frames.")
            return

        X = np.array(reps, dtype=np.float32)

        # ── KMeans strict k=2 ─────────────────────────────────
        best_km, best_inertia = None, float("inf")
        for seed in range(10):       # 10 runs → meilleur résultat
            km = KMeans(n_clusters=2, n_init=1, max_iter=500,
                        random_state=seed)
            km.fit(X)
            if km.inertia_ < best_inertia:
                best_inertia, best_km = km.inertia_, km

        km = best_km
        self._centers = km.cluster_centers_

        # ── Seuil outlier ─────────────────────────────────────
        dists = np.array([
            np.linalg.norm(X[i] - self._centers[km.labels_[i]])
            for i in range(len(X))
        ])
        mu, sigma = dists.mean(), dists.std()
        self._thresh = mu + self.outlier_sigma * sigma

        # ── Labellisation des 2 clusters ──────────────────────
        # Convention : cluster avec Hue moyen plus FAIBLE = TEAM_A
        h0, h1 = self._centers[0][0], self._centers[1][0]
        if h0 <= h1:
            self._c2team = {0: TEAM_A, 1: TEAM_B}
        else:
            self._c2team = {0: TEAM_B, 1: TEAM_A}

        # ── Couleurs BGR vraies ───────────────────────────────
        for ci, tm in self._c2team.items():
            bgr = hsv_to_bgr(self._centers[ci])
            if tm == TEAM_A:
                self._bgr_team_a = bgr
            else:
                self._bgr_team_b = bgr

        self._done = True

        # Pré-assigner joueurs de la phase collecte
        n_special = 0
        for i, tid in enumerate(tids):
            if dists[i] > self._thresh:
                lbl = SPECIAL
                n_special += 1
            else:
                lbl = self._c2team[km.labels_[i]]
            self._cur[tid] = lbl
            self._hist[tid] = [lbl] * self._HLEN

        # Log
        print(f"\n[TeamCLF] ✓ Calibration OK — {len(reps)} joueurs")
        for ci, tm in self._c2team.items():
            h, s, v = self._centers[ci]
            bgr = self._bgr_team_a if tm == TEAM_A else self._bgr_team_b
            print(f"  {tm}  H={h:.1f} S={s:.1f} V={v:.1f}  BGR={bgr}")
        print(f"  SPECIAL (GK/arb) = {n_special}   seuil={self._thresh:.2f}\n")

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