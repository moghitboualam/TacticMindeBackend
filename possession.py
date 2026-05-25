import numpy as np
from collections import defaultdict
from config import BALL_POSSESSION_DIST_M

class PossessionTracker:
    def __init__(self, thresh=BALL_POSSESSION_DIST_M):
        self.thresh = thresh
        self.frames = defaultdict(int)
        self.total = 0

    def update(self, bx, by, players):
        best_id, best_team, best_d = None, None, float("inf")

        for tid, (xm, ym, team) in players.items():
            if team not in ["team_a", "team_b"]:
                continue

            d = np.hypot(xm - bx, ym - by)

            if d < best_d:
                best_d, best_id, best_team = d, tid, team

        if best_d < self.thresh and best_team:
            self.frames[best_team] += 1
            self.total += 1
            return best_id, best_team, best_d

        return None, None, best_d

    def pct(self):
        if self.total == 0:
            return {}
        return {t: round(v / self.total * 100, 1) for t, v in self.frames.items()}