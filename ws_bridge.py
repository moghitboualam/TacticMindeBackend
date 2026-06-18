"""
=============================================================================
WS_BRIDGE.PY — Pont WebSocket pour envoyer les données vers Three.js
=============================================================================
Ajoutez ce fichier dans votre dossier PFA.
Il démarre un serveur WebSocket en arrière-plan.
Dans main.py, appelez ws_bridge.send(players_3d_data, ball_pos) à chaque frame.

Installation :
    pip install websockets

Usage dans main.py :
    import ws_bridge
    ws_bridge.start()          # Une fois avant la boucle
    ws_bridge.send(tracked_for_3d, ball_pos)  # À chaque frame
=============================================================================
"""

import asyncio
import json
import threading
import time
import websockets

# ─── CONFIG ──────────────────────────────────────────────────────────────────
HOST = "localhost"
PORT = 8765

# Dimensions terrain FIFA (identiques à homography.py)
FIELD_W = 105.0
FIELD_H = 68.0

# ─── STATE INTERNE ───────────────────────────────────────────────────────────
_clients   = set()
_loop      = None
_last_data = None   # Dernière frame à diffuser


# =============================================================================
# CONVERSION DE COULEUR BGR (OpenCV) → HEX (Three.js)
# =============================================================================

def _bgr_to_hex(bgr_tuple):
    """
    Convertit un tuple BGR (OpenCV) en entier hexadécimal pour Three.js.
    Exemples : (0, 0, 255) → 0xff0000   (rouge)
               (255, 0, 0) → 0x0000ff   (bleu)
    """
    if bgr_tuple is None:
        return 0xffffff
    b, g, r = bgr_tuple
    return (r << 16) | (g << 8) | b


# =============================================================================
# SERVEUR WEBSOCKET ASYNCIO
# =============================================================================

async def _handler(websocket):
    """Gère une connexion Three.js et lui envoie les frames en continu."""
    _clients.add(websocket)
    print(f"[WS] Three.js connecté  ({len(_clients)} client(s))")
    try:
        while True:
            if _last_data is not None:
                await websocket.send(_last_data)
            await asyncio.sleep(0.04)   # ~25 fps max
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _clients.discard(websocket)
        print(f"[WS] Three.js déconnecté ({len(_clients)} client(s))")


async def _run_server():
    """Lance le serveur WebSocket."""
    async with websockets.serve(_handler, HOST, PORT):
        print(f"[WS] Serveur démarré → ws://{HOST}:{PORT}")
        await asyncio.Future()   # Tourne indéfiniment


def _thread_main():
    """Boucle asyncio dans un thread daemon."""
    global _loop
    _loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_loop)
    _loop.run_until_complete(_run_server())


# =============================================================================
# API PUBLIQUE
# =============================================================================

def start():
    """
    Démarre le serveur WebSocket dans un thread daemon.
    Appelez cette fonction UNE FOIS avant la boucle de tracking.
    """
    t = threading.Thread(target=_thread_main, daemon=True)
    t.start()
    time.sleep(0.3)   # Laisser le serveur démarrer


def send(players_3d_data: list, ball_pos=None, frame_idx: int = 0):
    """
    Sérialise et met en file d'attente les données pour tous les clients Three.js.

    Args:
        players_3d_data : liste de dicts venant de main.py (tracked_for_3d)
                          Chaque dict contient :
                            - 'id'         : int ou str
                            - 'field_pos'  : (x_m, y_m)  en mètres
                            - 'team_color' : tuple BGR (0-255)
                            - 'speed'      : float km/h
                            - 'has_ball'   : bool
        ball_pos        : (x_m, y_m) ou None
        frame_idx       : numéro de frame courant
    """
    global _last_data

    players_json = []
    for p in players_3d_data:
        fp = p.get("field_pos")
        if fp is None:
            continue
        xm, ym = fp

        # Convertir la couleur BGR → int hexadécimal pour Three.js
        color_hex = _bgr_to_hex(p.get("team_color", (200, 200, 200)))

        players_json.append({
            "id":       p.get("id", 0),
            "color":    color_hex,            # ex: 0xff4444
            "position": {
                "x": round(float(xm), 2),
                "y": 0.0,                     # sol
                "z": round(float(ym), 2),     # Y terrain → Z Three.js
            },
            "speed":    round(float(p.get("speed", 0.0)), 1),
            "has_ball": bool(p.get("has_ball", False)),
        })

    ball_json = None
    if ball_pos is not None:
        ball_json = {
            "x": round(float(ball_pos[0]), 2),
            "y": 0.0,
            "z": round(float(ball_pos[1]), 2),
        }

    payload = json.dumps({
        "players":   players_json,
        "ball":      ball_json,
        "frame":     frame_idx,
        "timestamp": time.time(),
        "field":     {"length": FIELD_W, "width": FIELD_H},
    })

    _last_data = payload