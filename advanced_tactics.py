# =============================================================================
# advanced_tactics.py — Analyse tactique avancée pour PFA
#
# Modules :
#   1. FormationEstimator  — détecte 4-3-3, 4-4-2, 3-5-2, etc.
#   2. ZoneAnalyzer        — zones terrain (defense/mid/attack) + occupation
#   3. DuelDetector        — détection duels (1v1 au sol / aérien)
#   4. ReIDBuffer          — ré-identification joueur après occlusion
#   5. EventLogger         — log unifié tous events (pass/shot/duel/intercept)
#   6. MatchStats          — stats finales style StatsBomb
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
# 1. FORMATION ESTIMATOR
# =============================================================================

class FormationEstimator:
    """
    Estime la formation tactique d'une équipe (4-3-3, 4-4-2, 3-5-2, etc.)
    à partir des positions terrain des joueurs.
    """

    KNOWN_FORMATIONS = {
        (4, 3, 3): "4-3-3",
        (4, 4, 2): "4-4-2",
        (4, 2, 3, 1): "4-2-3-1",
        (3, 5, 2): "3-5-2",
        (3, 4, 3): "3-4-3",
        (5, 3, 2): "5-3-2",
        (5, 4, 1): "5-4-1",
        (4, 1, 4, 1): "4-1-4-1",
        (4, 3, 2, 1): "4-3-2-1",
    }

    LINE_TOLERANCE_M = 8.0

    def __init__(self, smoothing: int = 60):
        self._history: dict = defaultdict(list)
        self._smoothing = smoothing

    def estimate(self, players_global: list, team: str) -> str:
        if len(players_global) < 7:
            return "?"

        xs = np.array([p[0] for p in players_global], dtype=np.float32)

        if team == TEAM_B:
            xs = FW - xs

        xs_sorted = np.sort(xs)
        xs_field = xs_sorted[1:]   # on retire le GK

        lines = self._cluster_1d(xs_field, tol=self.LINE_TOLERANCE_M)
        lines_sorted = tuple(sorted([len(l) for l in lines], reverse=False))

        formation_str = self._match_formation(lines_sorted)

        hist = self._history[team]
        hist.append(formation_str)
        if len(hist) > self._smoothing:
            hist.pop(0)

        from collections import Counter
        most_common = Counter(hist).most_common(1)[0][0]
        return most_common

    def _cluster_1d(self, xs: np.ndarray, tol: float) -> list:
        if len(xs) == 0:
            return []
        clusters = [[xs[0]]]
        for v in xs[1:]:
            if v - clusters[-1][-1] <= tol:
                clusters[-1].append(v)
            else:
                clusters.append([v])
        return clusters

    def _match_formation(self, lines: tuple) -> str:
        if lines in self.KNOWN_FORMATIONS:
            return self.KNOWN_FORMATIONS[lines]

        best, best_d = "?", float("inf")
        for known, name in self.KNOWN_FORMATIONS.items():
            l1 = list(lines)
            l2 = list(known)
            while len(l1) < len(l2): l1.insert(0, 0)
            while len(l2) < len(l1): l2.insert(0, 0)
            d = sum(abs(a-b) for a, b in zip(l1, l2))
            if d < best_d:
                best_d, best = d, name
        return best if best_d <= 3 else "?"

    def draw_formation_label(self, frame: np.ndarray,
                             formation_a: str, formation_b: str):
        h, w = frame.shape[:2]
        cv2.putText(frame, f"A: {formation_a}",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (100, 200, 255), 2)
        cv2.putText(frame, f"B: {formation_b}",
                    (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 150, 50), 2)
        return frame


# =============================================================================
# 2. ZONE ANALYZER
# =============================================================================

class ZoneAnalyzer:
    """
    Divise le terrain en zones et calcule l'occupation par équipe.
    """

    ZONES_X = ["defense", "mid", "attack"]
    ZONES_Y = ["left", "center", "right"]

    def __init__(self):
        self._counts = {
            TEAM_A: defaultdict(lambda: defaultdict(int)),
            TEAM_B: defaultdict(lambda: defaultdict(int)),
        }
        self._frames = 0

    def update(self, players: list):
        self._frames += 1
        for p in players:
            team = p.get("team")
            if team not in (TEAM_A, TEAM_B): continue
            xg, yg = p["field_pos_global"]
            zx = self._zone_x(xg, team)
            zy = self._zone_y(yg)
            self._counts[team][zx][zy] += 1

    def _zone_x(self, xg: float, team: str) -> str:
        t = FW / 3
        if team == TEAM_A:
            if xg < t:          return "defense"
            elif xg < 2*t:      return "mid"
            else:               return "attack"
        else:
            if xg > 2*t:        return "defense"
            elif xg > t:        return "mid"
            else:               return "attack"

    def _zone_y(self, yg: float) -> str:
        t = FH / 3
        if yg < t:              return "left"
        elif yg < 2*t:          return "center"
        else:                   return "right"

    def get_occupation(self, team: str) -> dict:
        total = sum(
            self._counts[team][zx][zy]
            for zx in self.ZONES_X for zy in self.ZONES_Y
        ) or 1
        result = {}
        for zx in self.ZONES_X:
            for zy in self.ZONES_Y:
                key = f"{zx}_{zy}"
                result[key] = round(
                    100 * self._counts[team][zx][zy] / total, 1
                )
        return result

    def draw_zone_grid(self, frame: np.ndarray,
                       minimap_x: int, minimap_y: int,
                       minimap_w: int, minimap_h: int):
        cell_w = minimap_w // 3
        cell_h = minimap_h // 3

        for ti, (team, base_color) in enumerate([
            (TEAM_A, (60, 120, 255)),
            (TEAM_B, (255, 100, 60)),
        ]):
            total = sum(
                self._counts[team][zx][zy]
                for zx in self.ZONES_X for zy in self.ZONES_Y
            ) or 1

            for xi, zx in enumerate(self.ZONES_X):
                for yi, zy in enumerate(self.ZONES_Y):
                    count = self._counts[team][zx][zy]
                    alpha = min(1.0, count / total * 6)

                    rx = minimap_x + xi * cell_w
                    ry = minimap_y + yi * cell_h

                    overlay = frame.copy()
                    col = tuple(int(c * alpha) for c in base_color)
                    cv2.rectangle(overlay,
                                  (rx, ry),
                                  (rx + cell_w, ry + cell_h),
                                  col, -1)
                    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

        return frame

    def summary(self) -> dict:
        return {
            "team_a": self.get_occupation(TEAM_A),
            "team_b": self.get_occupation(TEAM_B),
        }


# =============================================================================
# 3. DUEL DETECTOR
# =============================================================================

class DuelDetector:
    """
    Détecte les duels entre joueurs adverses proches.
    """

    DUEL_DIST_M      = 2.5
    MIN_SPEED_KMH    = 5.0
    DUEL_MIN_FRAMES  = 3
    AERIAL_SPEED_KMH = 18.0
    COOLDOWN_FRAMES  = 15

    def __init__(self):
        self.duels: list = []
        self._pairs: dict = defaultdict(lambda: {"streak": 0, "cooldown": 0})

    def update(self, players: list, frame_idx: int) -> list:
        new_duels = []

        for key in self._pairs:
            if self._pairs[key]["cooldown"] > 0:
                self._pairs[key]["cooldown"] -= 1

        team_a_players = [p for p in players if p["team"] == TEAM_A]
        team_b_players = [p for p in players if p["team"] == TEAM_B]

        for pa in team_a_players:
            for pb in team_b_players:
                pair_key = frozenset([pa["id"], pb["id"]])
                state = self._pairs[pair_key]

                if state["cooldown"] > 0:
                    continue

                xa, ya = pa["field_pos_global"]
                xb, yb = pb["field_pos_global"]
                dist = np.hypot(xa-xb, ya-yb)

                sa = pa.get("speed", 0)
                sb = pb.get("speed", 0)

                if (dist < self.DUEL_DIST_M
                        and sa > self.MIN_SPEED_KMH
                        and sb > self.MIN_SPEED_KMH):
                    state["streak"] += 1

                    if state["streak"] >= self.DUEL_MIN_FRAMES:
                        duel_type = (
                            "duel_aerial"
                            if (sa > self.AERIAL_SPEED_KMH
                                and sb > self.AERIAL_SPEED_KMH)
                            else "duel_ground"
                        )
                        ev = {
                            "type"      : duel_type,
                            "tid_a"     : pa["id"],
                            "tid_b"     : pb["id"],
                            "frame"     : frame_idx,
                            "ball_x"    : round((xa+xb)/2, 2),
                            "ball_y"    : round((ya+yb)/2, 2),
                            "speed_a"   : round(sa, 1),
                            "speed_b"   : round(sb, 1),
                            "distance_m": round(dist, 2),
                        }
                        self.duels.append(ev)
                        new_duels.append(ev)
                        state["streak"]   = 0
                        state["cooldown"] = self.COOLDOWN_FRAMES
                else:
                    state["streak"] = max(0, state["streak"] - 1)

        return new_duels

    def draw_duels(self, frame: np.ndarray, players: list) -> np.ndarray:
        team_a = {p["id"]: p for p in players if p["team"] == TEAM_A}
        team_b = {p["id"]: p for p in players if p["team"] == TEAM_B}

        for ev in self.duels[-5:]:
            ta = team_a.get(ev["tid_a"])
            tb = team_b.get(ev["tid_b"])
            for pl in [ta, tb]:
                if pl and "foot_point" in pl:
                    cv2.circle(frame, pl["foot_point"], 20, (0, 0, 255), 2)
                    cv2.putText(frame, "DUEL",
                                (pl["foot_point"][0]-20, pl["foot_point"][1]-25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)
        return frame

    def summary(self) -> dict:
        ground = sum(1 for d in self.duels if d["type"] == "duel_ground")
        aerial = sum(1 for d in self.duels if d["type"] == "duel_aerial")
        return {
            "duels_total"  : len(self.duels),
            "duels_ground" : ground,
            "duels_aerial" : aerial,
        }


# =============================================================================
# 4. ReID BUFFER
# =============================================================================

class ReIDBuffer:
    """
    Maintient une mémoire des apparences visuelles des joueurs.
    """

    MAX_AGE_FRAMES = 90
    COLOR_THRESH   = 25.0
    POS_THRESH_M   = 8.0

    def __init__(self):
        self._memory: dict = {}
        self._id_map: dict = {}

    def update_player(self, tid: int, color_hsv: np.ndarray,
                      pos_global, team: str):
        self._memory[tid] = {
            "color" : color_hsv,
            "pos"   : pos_global,
            "age"   : 0,
            "team"  : team,
        }

    def try_reassign(self, new_tid: int, color_hsv: np.ndarray,
                     pos_global) -> Optional[int]:
        if new_tid in self._memory:
            return new_tid

        best_tid, best_score = None, float("inf")
        for orig_tid, info in self._memory.items():
            if info["age"] == 0:
                continue

            d_color = np.linalg.norm(color_hsv - info["color"])
            if d_color > self.COLOR_THRESH:
                continue

            if pos_global and info["pos"]:
                d_pos = np.hypot(
                    pos_global[0] - info["pos"][0],
                    pos_global[1] - info["pos"][1]
                )
                if d_pos > self.POS_THRESH_M:
                    continue
            else:
                d_pos = 0

            score = d_color + d_pos * 2
            if score < best_score:
                best_score, best_tid = score, orig_tid

        if best_tid is not None:
            self._id_map[new_tid] = best_tid
            return best_tid
        return None

    def age_all(self, active_tids: set):
        to_del = []
        for tid in list(self._memory.keys()):
            if tid not in active_tids:
                self._memory[tid]["age"] += 1
                if self._memory[tid]["age"] > self.MAX_AGE_FRAMES:
                    to_del.append(tid)
        for tid in to_del:
            del self._memory[tid]

    def resolve(self, tid: int) -> int:
        return self._id_map.get(tid, tid)


# =============================================================================
# 5. EVENT LOGGER
# =============================================================================

class EventLogger:
    """
    Agrège tous les events du match en un seul objet.
    """

    EVENT_TYPES = ["pass", "interception", "shot", "cross",
                   "duel_ground", "duel_aerial"]

    def __init__(self):
        self._events: list = []

    def log(self, event: dict):
        if event and event.get("type") in self.EVENT_TYPES:
            self._events.append(event)

    def log_many(self, events: list):
        for ev in events:
            self.log(ev)

    def get_all(self) -> list:
        return self._events

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self._events) if self._events else None

    def summary(self) -> dict:
        from collections import Counter
        by_type = Counter(e["type"] for e in self._events)
        by_team_type = defaultdict(lambda: defaultdict(int))
        for ev in self._events:
            team = ev.get("team", "?")
            by_team_type[team][ev["type"]] += 1
        return {
            "total_events": len(self._events),
            "by_type"     : dict(by_type),
            "team_a"      : dict(by_team_type.get(TEAM_A, {})),
            "team_b"      : dict(by_team_type.get(TEAM_B, {})),
        }

    def print_summary(self):
        s = self.summary()
        print("\n── EVENTS MATCH ────────────────────────────────────────")
        print(f"  Total events : {s['total_events']}")
        for k, v in s["by_type"].items():
            print(f"  {k:20s} : {v}")
        print(f"\n  Team A : {s['team_a']}")
        print(f"  Team B : {s['team_b']}")
        print("────────────────────────────────────────────────────────")


# =============================================================================
# 6. MATCH STATS
# =============================================================================

class MatchStats:
    """
    Calcule et formate les stats finales du match.
    """

    def __init__(self):
        self._player_stats: dict = defaultdict(lambda: {
            "team"           : UNKNOWN,
            "distance_m"     : 0.0,
            "speed_max"      : 0.0,
            "speed_avg_sum"  : 0.0,
            "speed_frames"   : 0,
            "sprint_count"   : 0,
            "passes"         : 0,
            "shots"          : 0,
            "duels_won"      : 0,
            "duels_lost"     : 0,
            "has_ball_frames": 0,
            "zones"          : defaultdict(int),
        })
        self._team_stats = {
            TEAM_A: defaultdict(float),
            TEAM_B: defaultdict(float),
        }

    def update_from_row(self, row: dict):
        tid  = row["track_id"]
        team = row.get("team", UNKNOWN)
        ps   = self._player_stats[tid]
        ps["team"]          = team
        ps["distance_m"]    = max(ps["distance_m"],   row.get("distance_m", 0))
        ps["speed_max"]     = max(ps["speed_max"],    row.get("speed_kmh", 0))
        ps["speed_avg_sum"] += row.get("speed_kmh", 0)
        ps["speed_frames"]  += 1
        ps["sprint_count"]  = max(ps["sprint_count"], row.get("sprint_count", 0))
        if row.get("has_ball"): ps["has_ball_frames"] += 1
        zone = row.get("zone", "unknown")
        if zone: ps["zones"][zone] += 1

    def update_from_events(self, events: list):
        for ev in events:
            t   = ev.get("type")
            tid = ev.get("tid") or ev.get("from_tid") or ev.get("tid_a")
            if tid is None: continue
            ps = self._player_stats[tid]
            if t == "pass"         : ps["passes"] += 1
            elif t == "shot"       : ps["shots"]  += 1
            elif t == "duel_ground": ps["duels_won"] += 1
            elif t == "duel_aerial": ps["duels_won"] += 1

    def to_dict(self) -> dict:
        players = {}
        for tid, ps in self._player_stats.items():
            sf = ps["speed_frames"] or 1
            dom_zone = max(ps["zones"], key=ps["zones"].get) if ps["zones"] else "?"
            players[str(tid)] = {
                "team"             : ps["team"],
                "distance_m"       : round(ps["distance_m"], 1),
                "speed_max_kmh"    : round(ps["speed_max"],  1),
                "speed_avg_kmh"    : round(ps["speed_avg_sum"] / sf, 1),
                "sprint_count"     : ps["sprint_count"],
                "passes"           : ps["passes"],
                "shots"            : ps["shots"],
                "duels_won"        : ps["duels_won"],
                "possession_frames": ps["has_ball_frames"],
                "dominant_zone"    : dom_zone,
            }
        return {"players": players}

    def print_top_players(self, n: int = 5):
        ps = self._player_stats
        print(f"\n── TOP {n} DISTANCE ───────────────────────────────────")
        top = sorted(ps.items(), key=lambda x: x[1]["distance_m"], reverse=True)[:n]
        for tid, s in top:
            sf = s["speed_frames"] or 1
            print(f"  [{s['team']:6s}] ID={tid:<4}"
                  f" dist={s['distance_m']:.0f}m"
                  f" vmax={s['speed_max']:.1f}km/h"
                  f" sprints={s['sprint_count']}"
                  f" passes={s['passes']}")
        print("────────────────────────────────────────────────────────")