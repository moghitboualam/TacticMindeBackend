# ============================================================
# db_manager.py
# Architecture multi-matchs : SQLite + export JSON
# Tables : matches, players, tracking_frames, match_summary
# ============================================================

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional


DB_PATH = "football_analytics.db"

SCHEMA = """
-- ── Table des matchs ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS matches (
    match_id        TEXT PRIMARY KEY,
    date            TEXT NOT NULL,
    team_home       TEXT,
    team_away       TEXT,
    competition     TEXT,
    video_path      TEXT,
    fps             REAL,
    total_frames    INTEGER,
    duration_sec    REAL,
    processed_at    TEXT
);

-- ── Table des joueurs (référentiel équipe) ────────────────
CREATE TABLE IF NOT EXISTS players (
    player_id       TEXT PRIMARY KEY,   -- ex: "team_a_7"
    jersey_number   INTEGER,
    name            TEXT,
    team            TEXT,               -- "team_a" | "team_b"
    position        TEXT                -- GK, DEF, MID, FWD
);

-- ── Données de tracking frame par frame ──────────────────
CREATE TABLE IF NOT EXISTS tracking_frames (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id        TEXT NOT NULL,
    frame           INTEGER NOT NULL,
    track_id        INTEGER NOT NULL,
    player_id       TEXT,               -- NULL si non identifié
    team            TEXT,
    jersey_number   INTEGER,
    x_px            INTEGER,
    y_px            INTEGER,
    x_m             REAL,
    y_m             REAL,
    speed_kmh       REAL,
    distance_m      REAL,
    is_warmup       INTEGER,            -- 0/1
    ball_distance_m REAL,               -- distance au ballon
    has_ball        INTEGER,            -- 0/1
    FOREIGN KEY (match_id) REFERENCES matches(match_id)
);

-- ── Résumé par joueur par match ────────────────────────────
CREATE TABLE IF NOT EXISTS match_summary (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id            TEXT NOT NULL,
    track_id            INTEGER NOT NULL,
    player_id           TEXT,
    team                TEXT,
    jersey_number       INTEGER,
    distance_total_m    REAL,
    speed_max_kmh       REAL,
    speed_avg_kmh       REAL,
    sprint_count        INTEGER,        -- passages > 25 km/h
    sprint_distance_m   REAL,
    walk_time_s         REAL,
    jog_time_s          REAL,
    run_time_s          REAL,
    sprint_time_s       REAL,
    possession_frames   INTEGER,        -- frames avec ballon proche
    FOREIGN KEY (match_id) REFERENCES matches(match_id)
);

-- ── Événements du ballon ──────────────────────────────────
CREATE TABLE IF NOT EXISTS ball_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id        TEXT NOT NULL,
    frame           INTEGER NOT NULL,
    x_m             REAL,
    y_m             REAL,
    speed_kmh       REAL,
    nearest_player  INTEGER,            -- track_id
    nearest_team    TEXT
);

-- Index pour les requêtes fréquentes
CREATE INDEX IF NOT EXISTS idx_tracking_match  ON tracking_frames (match_id);
CREATE INDEX IF NOT EXISTS idx_tracking_player ON tracking_frames (match_id, track_id);
CREATE INDEX IF NOT EXISTS idx_summary_match   ON match_summary   (match_id);
"""


class DBManager:
    """
    Gère la persistance multi-matchs en SQLite.
    Usage :
        db = DBManager()
        db.create_match("match_001", ...)
        db.insert_frame_batch(rows)
        db.finalize_match("match_001", df)
        db.export_match_json("match_001", "rapport.json")
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._conn   = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        print(f"[DB] Base initialisée : {db_path}")

    # ── Matchs ───────────────────────────────────────────────

    def create_match(self, match_id: str, team_home: str = "",
                     team_away: str = "", competition: str = "",
                     video_path: str = "", fps: float = 25.0,
                     total_frames: int = 0) -> str:
        """Crée ou met à jour un enregistrement de match."""
        date = datetime.now().strftime("%Y-%m-%d")
        self._conn.execute("""
            INSERT OR REPLACE INTO matches
            (match_id, date, team_home, team_away, competition,
             video_path, fps, total_frames, processed_at)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (match_id, date, team_home, team_away, competition,
              video_path, fps, total_frames,
              datetime.now().isoformat()))
        self._conn.commit()
        return match_id

    # ── Joueurs ───────────────────────────────────────────────

    def upsert_player(self, player_id: str, jersey_number: int,
                      name: str = "", team: str = "",
                      position: str = ""):
        self._conn.execute("""
            INSERT OR REPLACE INTO players
            (player_id, jersey_number, name, team, position)
            VALUES (?,?,?,?,?)
        """, (player_id, jersey_number, name, team, position))
        self._conn.commit()

    def load_squad(self, squad_json_path: str):
        """
        Charge un effectif depuis un fichier JSON.
        Format attendu :
        [{"player_id":"team_a_7","jersey_number":7,"name":"Ronaldo",
          "team":"team_a","position":"FWD"}, ...]
        """
        with open(squad_json_path) as f:
            squad = json.load(f)
        for p in squad:
            self.upsert_player(**p)
        print(f"[DB] {len(squad)} joueurs chargés.")

    # ── Tracking frames ───────────────────────────────────────

    def insert_frame_batch(self, rows: list):
        """
        Insère une liste de dicts de frames.
        Clés attendues : match_id, frame, track_id, team,
        jersey_number, x_px, y_px, x_m, y_m, speed_kmh,
        distance_m, is_warmup, ball_distance_m, has_ball
        """
        if not rows:
            return
        self._conn.executemany("""
            INSERT INTO tracking_frames
            (match_id, frame, track_id, player_id, team, jersey_number,
             x_px, y_px, x_m, y_m, speed_kmh, distance_m,
             is_warmup, ball_distance_m, has_ball)
            VALUES
            (:match_id, :frame, :track_id, :player_id, :team,
             :jersey_number, :x_px, :y_px, :x_m, :y_m,
             :speed_kmh, :distance_m, :is_warmup,
             :ball_distance_m, :has_ball)
        """, rows)
        self._conn.commit()

    def insert_ball_event(self, match_id: str, frame: int,
                          x_m: float, y_m: float,
                          speed_kmh: float,
                          nearest_player: int, nearest_team: str):
        self._conn.execute("""
            INSERT INTO ball_events
            (match_id, frame, x_m, y_m, speed_kmh,
             nearest_player, nearest_team)
            VALUES (?,?,?,?,?,?,?)
        """, (match_id, frame, x_m, y_m, speed_kmh,
              nearest_player, nearest_team))

    # ── Résumé final ──────────────────────────────────────────

    def finalize_match(self, match_id: str, fps: float = 25.0):
        """
        Calcule et stocke le résumé agrégé par joueur
        à partir des données de tracking_frames.
        """
        rows = self._conn.execute("""
            SELECT track_id, player_id, team, jersey_number,
                   MAX(distance_m)      AS dist_total,
                   MAX(speed_kmh)       AS vmax,
                   AVG(speed_kmh)       AS vmoy,
                   SUM(has_ball)        AS possession_frames,
                   COUNT(*)             AS total_frames
            FROM tracking_frames
            WHERE match_id=? AND is_warmup=0
            GROUP BY track_id
        """, (match_id,)).fetchall()

        fps_f = float(fps) if fps else 25.0
        summaries = []

        for r in rows:
            # Zones de vitesse
            zone_frames = self._conn.execute("""
                SELECT
                  SUM(CASE WHEN speed_kmh < 7  THEN 1 ELSE 0 END) AS walk,
                  SUM(CASE WHEN speed_kmh >= 7  AND speed_kmh < 15 THEN 1 ELSE 0 END) AS jog,
                  SUM(CASE WHEN speed_kmh >= 15 AND speed_kmh < 25 THEN 1 ELSE 0 END) AS run,
                  SUM(CASE WHEN speed_kmh >= 25 THEN 1 ELSE 0 END) AS sprint
                FROM tracking_frames
                WHERE match_id=? AND track_id=? AND is_warmup=0
            """, (match_id, r["track_id"])).fetchone()

            # Compte les sprints (transitions 0→1)
            sprint_data = self._conn.execute("""
                SELECT speed_kmh FROM tracking_frames
                WHERE match_id=? AND track_id=? AND is_warmup=0
                ORDER BY frame
            """, (match_id, r["track_id"])).fetchall()

            sprint_count = 0
            in_sprint = False
            sprint_dist = 0.0
            for i, sd in enumerate(sprint_data):
                if sd["speed_kmh"] >= 25 and not in_sprint:
                    sprint_count += 1
                    in_sprint = True
                elif sd["speed_kmh"] < 25:
                    in_sprint = False

            # Distance en sprint = vmax_zone * temps_zone (approx)
            sprint_dist = (zone_frames["sprint"] or 0) / fps_f * \
                          (r["vmax"] or 0) / 3.6 * 0.5  # estimation

            summaries.append({
                "match_id":          match_id,
                "track_id":          r["track_id"],
                "player_id":         r["player_id"],
                "team":              r["team"],
                "jersey_number":     r["jersey_number"],
                "distance_total_m":  round(r["dist_total"] or 0, 1),
                "speed_max_kmh":     round(r["vmax"] or 0, 1),
                "speed_avg_kmh":     round(r["vmoy"] or 0, 1),
                "sprint_count":      sprint_count,
                "sprint_distance_m": round(sprint_dist, 1),
                "walk_time_s":       round((zone_frames["walk"]   or 0) / fps_f, 1),
                "jog_time_s":        round((zone_frames["jog"]    or 0) / fps_f, 1),
                "run_time_s":        round((zone_frames["run"]    or 0) / fps_f, 1),
                "sprint_time_s":     round((zone_frames["sprint"] or 0) / fps_f, 1),
                "possession_frames": r["possession_frames"] or 0,
            })

        self._conn.executemany("""
            INSERT OR REPLACE INTO match_summary
            (match_id, track_id, player_id, team, jersey_number,
             distance_total_m, speed_max_kmh, speed_avg_kmh,
             sprint_count, sprint_distance_m,
             walk_time_s, jog_time_s, run_time_s, sprint_time_s,
             possession_frames)
            VALUES
            (:match_id, :track_id, :player_id, :team, :jersey_number,
             :distance_total_m, :speed_max_kmh, :speed_avg_kmh,
             :sprint_count, :sprint_distance_m,
             :walk_time_s, :jog_time_s, :run_time_s, :sprint_time_s,
             :possession_frames)
        """, summaries)
        self._conn.commit()

        # Mise à jour durée du match
        max_frame = self._conn.execute(
            "SELECT MAX(frame) FROM tracking_frames WHERE match_id=?",
            (match_id,)).fetchone()[0] or 0
        self._conn.execute(
            "UPDATE matches SET total_frames=?, duration_sec=? WHERE match_id=?",
            (max_frame, round(max_frame / fps_f, 1), match_id))
        self._conn.commit()
        print(f"[DB] Résumé finalisé pour {match_id} — {len(summaries)} joueurs.")

    # ── Export JSON ───────────────────────────────────────────

    def export_match_json(self, match_id: str,
                          output_path: Optional[str] = None) -> str:
        """
        Exporte un rapport complet du match en JSON.
        Structure : { match, players: [{summary, zones}] }
        """
        match = dict(self._conn.execute(
            "SELECT * FROM matches WHERE match_id=?",
            (match_id,)).fetchone() or {})

        summaries = [dict(r) for r in self._conn.execute(
            "SELECT * FROM match_summary WHERE match_id=? ORDER BY team, jersey_number",
            (match_id,)).fetchall()]

        # Possession par équipe
        total_poss = sum(s["possession_frames"] for s in summaries)
        poss_by_team = {}
        for s in summaries:
            t = s["team"] or UNKNOWN
            poss_by_team[t] = poss_by_team.get(t, 0) + s["possession_frames"]
        if total_poss > 0:
            poss_pct = {t: round(v / total_poss * 100, 1)
                        for t, v in poss_by_team.items()}
        else:
            poss_pct = {}

        report = {
            "match":           match,
            "possession_pct":  poss_pct,
            "players":         summaries,
            "exported_at":     datetime.now().isoformat(),
        }

        output_path = output_path or f"report_{match_id}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[DB] Export JSON → {output_path}")
        return output_path

    # ── Requêtes analytiques multi-matchs ────────────────────

    def player_season_stats(self, player_id: str) -> list:
        """Retourne les stats agrégées d'un joueur sur tous les matchs."""
        rows = self._conn.execute("""
            SELECT
                ms.match_id,
                m.date,
                m.competition,
                ms.distance_total_m,
                ms.speed_max_kmh,
                ms.sprint_count,
                ms.sprint_time_s
            FROM match_summary ms
            JOIN matches m ON ms.match_id = m.match_id
            WHERE ms.player_id = ?
            ORDER BY m.date
        """, (player_id,)).fetchall()
        return [dict(r) for r in rows]

    def team_match_comparison(self, match_id: str) -> dict:
        """Compare les deux équipes sur un match."""
        rows = self._conn.execute("""
            SELECT
                team,
                COUNT(DISTINCT track_id)        AS players_detected,
                AVG(distance_total_m)           AS avg_distance,
                MAX(speed_max_kmh)              AS team_vmax,
                SUM(sprint_count)               AS total_sprints,
                SUM(possession_frames)          AS total_possession
            FROM match_summary
            WHERE match_id=?
            GROUP BY team
        """, (match_id,)).fetchall()
        return {r["team"]: dict(r) for r in rows}

    def close(self):
        self._conn.close()


# ── Exemple de structure JSON d'un effectif (squad.json) ────
SQUAD_EXAMPLE = [
    {"player_id": "team_a_10", "jersey_number": 10,
     "name": "Joueur A10", "team": "team_a", "position": "MID"},
    {"player_id": "team_a_9",  "jersey_number": 9,
     "name": "Joueur A9",  "team": "team_a", "position": "FWD"},
    {"player_id": "team_b_4",  "jersey_number": 4,
     "name": "Joueur B4",  "team": "team_b", "position": "DEF"},
]