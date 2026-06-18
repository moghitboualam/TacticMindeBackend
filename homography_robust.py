"""
=============================================================================
HOMOGRAPHY_ROBUST.PY
=============================================================================
Deux fonctions autonomes à intégrer dans auto_calibration_yolo.py :

  1. compute_homography_robust(img_pts, field_pts, img_w, img_h)
       → Filtre les points AVANT findHomography, multi-passes RANSAC,
         validation stricte. Retourne (H, inlier_ip, inlier_fp, err, valid).

  2. manual_calibration_fallback(video_path, img_w, img_h)
       → Pause sur le premier frame, clic sur 4+ points avec prévisualisation
         en temps réel, retourne (img_pts, field_pts) prêts pour findHomography.

Usage dans auto_calibration_yolo.py :

    from homography_robust import compute_homography_robust, manual_calibration_fallback

    H, ip_in, fp_in, err, valid = compute_homography_robust(
        all_img_pts, all_field_pts, img_w, img_h)

    if not valid:
        ip_man, fp_man = manual_calibration_fallback(video_path, img_w, img_h)
        H, ip_in, fp_in, err, valid = compute_homography_robust(
            ip_man, fp_man, img_w, img_h)
=============================================================================
"""

import cv2
import numpy as np

FIELD_W = 105.0
FIELD_H = 68.0


# =============================================================================
# PARTIE 1 — FILTRAGE GÉOMÉTRIQUE + RANSAC ROBUSTE
# =============================================================================

def compute_homography_robust(img_pts, field_pts, img_w, img_h,
                               min_inliers=4, max_error_m=5.0):
    """
    Calcule une homographie robuste en 4 étapes :
      A) Filtrage géométrique des points aberrants
      B) Multi-passes RANSAC du plus strict au plus tolérant
      C) Validation de H (cohérence géométrique + erreur)
      D) Retour des inliers propres

    Paramètres :
      img_pts    : list de [x, y] — coordonnées image (pixels)
      field_pts  : list de [x, y] — coordonnées terrain (mètres)
      img_w/h    : dimensions de la frame vidéo
      min_inliers: nombre minimum d'inliers pour accepter H
      max_error_m: erreur de reprojection max acceptée en mètres

    Retourne :
      (H, inlier_img_pts, inlier_field_pts, error_m, is_valid)
      Si échec : (None, [], [], 999.0, False)
    """
    if len(img_pts) < 4:
        print(f"  [ROBUST] Pas assez de points : {len(img_pts)} < 4")
        return None, [], [], 999.0, False

    # ── ÉTAPE A : Filtrage géométrique ────────────────────────────────────
    img_f, field_f = _filter_geometric(img_pts, field_pts, img_w, img_h)

    if len(img_f) < 4:
        print(f"  [ROBUST] Après filtrage : {len(img_f)} points — insuffisant")
        return None, [], [], 999.0, False

    # ── ÉTAPE B : Multi-passes RANSAC ─────────────────────────────────────
    H, mask, err, n_in = _ransac_multi_pass(img_f, field_f)

    if H is None or n_in < min_inliers:
        print(f"  [ROBUST] RANSAC échoué — {n_in} inliers < {min_inliers}")
        return None, [], [], 999.0, False

    # Extraire les inliers
    mask_flat = mask.ravel().astype(bool)
    ip_in  = [img_f[i]   for i in range(len(img_f))   if mask_flat[i]]
    fp_in  = [field_f[i] for i in range(len(field_f)) if mask_flat[i]]

    # ── ÉTAPE C : Validation de H ─────────────────────────────────────────
    err_v, valid, reason = _validate_H(H, ip_in, fp_in, img_w, img_h,
                                        max_error_m)

    print(f"  [ROBUST] {n_in}/{len(img_f)} inliers | "
          f"err={err_v:.3f}m | valide={valid} ({reason})")

    return H, ip_in, fp_in, err_v, valid


# ─────────────────────────────────────────────────────────────────────────────
# A. Filtrage géométrique
# ─────────────────────────────────────────────────────────────────────────────

def _filter_geometric(img_pts, field_pts, img_w, img_h):
    """
    Supprime les points aberrants selon 4 règles avant findHomography.

    Règle 1 — Point image hors frame (avec marge de 30px)
    Règle 2 — Doublon terrain : deux points terrain < 3m ET positions image
               > 200px d'écart → contradiction impossible à résoudre par RANSAC
    Règle 3 — Inversion gauche/droite globale : si les points terrain à x≈0
               sont en moyenne à DROITE des points à x≈105 dans l'image,
               la caméra est retournée ou les classes sont swappées
    Règle 4 — Outlier de distance : un point dont le ratio distance_image /
               distance_terrain est ×5 plus grand que la médiane est aberrant
    """
    n_in = len(img_pts)
    kept = list(range(n_in))   # indices à garder

    # ── Règle 1 : hors frame ──────────────────────────────────────────────
    margin = 30
    r1_kept = []
    for i in kept:
        ix, iy = img_pts[i]
        if (-margin <= ix <= img_w + margin and
                -margin <= iy <= img_h + margin):
            r1_kept.append(i)
        else:
            print(f"  [GEO R1] Exclu idx={i} px=({ix:.0f},{iy:.0f}) "
                  f"hors frame {img_w}×{img_h}")
    kept = r1_kept

    # ── Règle 2 : doublon terrain contradictoire ───────────────────────────
    r2_kept = []
    excluded_r2 = set()
    for i in kept:
        if i in excluded_r2:
            continue
        fx_i, fy_i = field_pts[i]
        ix_i, iy_i = img_pts[i]
        for j in kept:
            if j <= i or j in excluded_r2:
                continue
            fx_j, fy_j = field_pts[j]
            ix_j, iy_j = img_pts[j]
            d_terrain = np.hypot(fx_i - fx_j, fy_i - fy_j)
            d_image   = np.hypot(ix_i - ix_j, iy_i - iy_j)
            if d_terrain < 3.0 and d_image > 200:
                # Garder le point avec la plus haute confiance
                # (ici on n'a pas la conf → garder le premier rencontré)
                excluded_r2.add(j)
                print(f"  [GEO R2] Doublon terrain idx={j} "
                      f"terrain=({fx_j:.1f},{fy_j:.1f}) "
                      f"à {d_image:.0f}px de idx={i} "
                      f"alors que dist terrain={d_terrain:.1f}m → exclu")
        if i not in excluded_r2:
            r2_kept.append(i)
    kept = r2_kept

    if len(kept) < 4:
        return [img_pts[i] for i in kept], [field_pts[i] for i in kept]

    # ── Règle 3 : inversion globale gauche/droite ─────────────────────────
    left_x_img  = [img_pts[i][0] for i in kept if field_pts[i][0] < 15]
    right_x_img = [img_pts[i][0] for i in kept if field_pts[i][0] > 90]

    if left_x_img and right_x_img:
        mean_left  = np.mean(left_x_img)
        mean_right = np.mean(right_x_img)
        if mean_left > mean_right:
            # Inversion détectée : garder le groupe le plus nombreux
            n_left  = len(left_x_img)
            n_right = len(right_x_img)
            if n_left >= n_right:
                # Supprimer les points droite
                kept = [i for i in kept if field_pts[i][0] <= 90]
                print(f"  [GEO R3] Inversion G/D — suppression "
                      f"{n_right} points côté droit terrain")
            else:
                kept = [i for i in kept if field_pts[i][0] >= 15]
                print(f"  [GEO R3] Inversion G/D — suppression "
                      f"{n_left} points côté gauche terrain")

    if len(kept) < 4:
        return [img_pts[i] for i in kept], [field_pts[i] for i in kept]

    # ── Règle 4 : outlier de ratio distance ───────────────────────────────
    # Pour chaque paire de points, ratio = dist_image / dist_terrain
    # Un point cohérent a un ratio stable avec ses voisins
    ratios_par_point = []
    for i in kept:
        rs = []
        for j in kept:
            if i == j:
                continue
            d_t = np.hypot(field_pts[i][0] - field_pts[j][0],
                           field_pts[i][1] - field_pts[j][1])
            d_i = np.hypot(img_pts[i][0]   - img_pts[j][0],
                           img_pts[i][1]   - img_pts[j][1])
            if d_t > 2.0:   # ignorer les paires trop proches
                rs.append(d_i / d_t)
        ratios_par_point.append(np.median(rs) if rs else 0.0)

    if ratios_par_point:
        median_ratio = np.median(ratios_par_point)
        r4_kept = []
        for idx_kept, i in enumerate(kept):
            r = ratios_par_point[idx_kept]
            # Tolérance ×5 par rapport à la médiane
            if median_ratio > 0 and (r > median_ratio * 5 or
                                      r < median_ratio / 5):
                print(f"  [GEO R4] Outlier ratio idx={i} "
                      f"ratio={r:.2f} (médiane={median_ratio:.2f}) → exclu")
            else:
                r4_kept.append(i)
        kept = r4_kept

    n_out = n_in - len(kept)
    if n_out > 0:
        print(f"  [GEO-FILTER] {n_in} → {len(kept)} points "
              f"({n_out} exclus au total)")

    return [img_pts[i] for i in kept], [field_pts[i] for i in kept]


# ─────────────────────────────────────────────────────────────────────────────
# B. Multi-passes RANSAC
# ─────────────────────────────────────────────────────────────────────────────

def _ransac_multi_pass(img_pts, field_pts):
    """
    Tente findHomography avec 4 configurations, du plus strict au plus tolérant.
    Retourne la meilleure (H, mask, error, n_inliers).
    """
    ip = np.float32(img_pts)
    fp = np.float32(field_pts)

    best = (None, None, 999.0, 0)

    configs = [
        # (seuil_px, méthode,             maxIters, confidence)
        (3.0,  cv2.RANSAC,       5000, 0.999),   # strict
        (5.0,  cv2.RANSAC,       5000, 0.999),   # standard
        (8.0,  cv2.RANSAC,       8000, 0.9999),  # tolérant
        (5.0,  cv2.LMEDS,        0,    0.99),    # LMedS — pas de seuil
    ]

    for thresh, method, iters, conf in configs:
        try:
            kw = dict(method=method, ransacReprojThreshold=thresh,
                      confidence=conf)
            if iters > 0:
                kw["maxIters"] = iters
            H, mask = cv2.findHomography(ip, fp, **kw)
        except cv2.error:
            continue

        if H is None or mask is None:
            continue

        n_in = int(mask.ravel().sum())
        if n_in < 4:
            continue

        err = _reproj_error(H, ip[mask.ravel()==1], fp[mask.ravel()==1])

        if (n_in > best[3] or (n_in == best[3] and err < best[2])):
            best = (H, mask, err, n_in)
            print(f"  [RANSAC] seuil={thresh}px méthode={method} → "
                  f"{n_in}/{len(ip)} inliers err={err:.3f}m ✓")

    return best


def _reproj_error(H, img_pts, field_pts):
    errors = []
    for ip, fp in zip(img_pts, field_pts):
        p = H @ np.array([ip[0], ip[1], 1.0], dtype=np.float64)
        if abs(p[2]) > 1e-8:
            p /= p[2]
            errors.append(np.linalg.norm(p[:2] - np.array(fp)))
    return float(np.mean(errors)) if errors else 999.0


# ─────────────────────────────────────────────────────────────────────────────
# C. Validation de H
# ─────────────────────────────────────────────────────────────────────────────

def _validate_H(H, ip_in, fp_in, img_w, img_h, max_error_m):
    """
    3 critères de validation :
      1. Erreur de reprojection < max_error_m
      2. Les 4 coins du terrain forment un quadrilatère convexe dans l'image
      3. L'aire projetée est ≥ 5% de la frame
    """
    if H is None:
        return 999.0, False, "H est None"

    err = _reproj_error(H, ip_in, fp_in)
    if err > max_error_m:
        return err, False, f"err={err:.2f}m > seuil={max_error_m}m"

    # Projeter les 4 coins du terrain dans l'image
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return err, False, "H non inversible"

    corners = np.float32([[0,0],[FIELD_W,0],
                           [FIELD_W,FIELD_H],[0,FIELD_H]]).reshape(-1,1,2)
    try:
        proj = cv2.perspectiveTransform(corners, Hi).reshape(4, 2)
    except cv2.error:
        return err, False, "perspectiveTransform échoué"

    if not np.all(np.isfinite(proj)):
        return err, False, "coordonnées infinies"

    # Convexité (sens cohérent)
    def cross2d(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    tl, tr, br, bl = proj
    signs = [np.sign(cross2d(tl,tr,br)), np.sign(cross2d(tr,br,bl)),
             np.sign(cross2d(br,bl,tl)), np.sign(cross2d(bl,tl,tr))]
    if not (all(s > 0 for s in signs) or all(s < 0 for s in signs)):
        return err, False, "terrain retourné (non convexe)"

    # Aire minimale
    area = cv2.contourArea(proj.astype(np.float32))
    min_area = img_w * img_h * 0.05
    if area < min_area:
        return err, False, f"aire={area:.0f}px² < min={min_area:.0f}px²"

    return err, True, "OK"


# =============================================================================
# PARTIE 2 — FALLBACK MANUEL COMPLET
# =============================================================================

# Points terrain prédéfinis pour le mode manuel (choix utilisateur)
MANUAL_FIELD_POINTS = {
    "1": ([0.0,    0.0],   "Coin haut-gauche"),
    "2": ([105.0,  0.0],   "Coin haut-droit"),
    "3": ([105.0,  68.0],  "Coin bas-droit"),
    "4": ([0.0,    68.0],  "Coin bas-gauche"),
    "5": ([52.5,   0.0],   "Milieu ligne haute"),
    "6": ([52.5,   68.0],  "Milieu ligne basse"),
    "7": ([52.5,   34.0],  "Centre terrain"),
    "8": ([16.5,   13.84], "Coin surface gauche HG"),
    "9": ([16.5,   54.16], "Coin surface gauche BG"),
    "0": ([88.5,   13.84], "Coin surface droite HD"),
    "a": ([88.5,   54.16], "Coin surface droite BD"),
}

# État global pour le callback souris
_state = {
    "img_pts":     [],    # points image cliqués
    "field_pts":   [],    # points terrain correspondants
    "next_field":  None,  # prochain point terrain attendu
    "frame_orig":  None,  # frame original (pour redessiner proprement)
    "scale":       1.0,
    "mode":        "select",   # "select" | "click"
    "selected_key": None,
}


def manual_calibration_fallback(video_path, img_w, img_h,
                                 min_points=4, window_w=1280):
    """
    Lance une interface de calibration manuelle en 2 étapes :

    Étape 1 — Sélection du point terrain (menu clavier)
      L'utilisateur tape une touche pour choisir quel point du terrain
      il va cliquer (ex: '1' = coin haut-gauche).

    Étape 2 — Clic sur l'image
      L'utilisateur clique sur le point correspondant dans la frame vidéo.

    L'interface affiche :
      - La frame vidéo avec les points déjà cliqués
      - Un aperçu de la projection en temps réel dès 4 points
      - Les instructions en overlay

    Contrôles :
      Touches 0-9, a → choisir le prochain point terrain
      Clic gauche    → valider la position image
      Z              → annuler le dernier point
      ESPACE         → valider et terminer (si ≥ min_points)
      ESC            → annuler tout

    Retourne (img_pts, field_pts) ou (None, None) si annulé.
    """
    # ── Charger le frame ──────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[MANUEL] Impossible d'ouvrir : {video_path}")
        return None, None
    ret, frame_orig = cap.read()
    cap.release()
    if not ret:
        print("[MANUEL] Impossible de lire le premier frame")
        return None, None

    # ── Calcul du scale d'affichage ───────────────────────────────────────
    scale = window_w / img_w
    disp_w = int(img_w * scale)
    disp_h = int(img_h * scale)

    # ── Réinitialiser l'état ──────────────────────────────────────────────
    _state["img_pts"]      = []
    _state["field_pts"]    = []
    _state["next_field"]   = None
    _state["frame_orig"]   = frame_orig
    _state["scale"]        = scale
    _state["mode"]         = "select"
    _state["selected_key"] = None

    WIN = "TactiMind — Calibration manuelle"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, disp_w, disp_h)
    cv2.setMouseCallback(WIN, _mouse_cb, WIN)

    print("\n" + "═"*58)
    print("  CALIBRATION MANUELLE — TactiMind")
    print("═"*58)
    print("  Touches  : 1-9, 0, a  → choisir le point terrain")
    print("  Clic G   : placer le point sur l'image")
    print("  Z        : annuler le dernier point")
    print(f"  ESPACE   : valider (minimum {min_points} points)")
    print("  ESC      : annuler")
    print("═"*58)
    _print_menu()

    result = None

    while True:
        disp = _render(frame_orig, scale, disp_w, disp_h, min_points)
        cv2.imshow(WIN, disp)
        key = cv2.waitKey(20) & 0xFF

        # ESC — annuler
        if key == 27:
            print("[MANUEL] Annulé.")
            result = (None, None)
            break

        # ESPACE — valider
        if key == ord(' '):
            n = len(_state["img_pts"])
            if n >= min_points:
                print(f"[MANUEL] ✓ {n} points validés.")
                result = (_state["img_pts"].copy(),
                          _state["field_pts"].copy())
                break
            else:
                print(f"[MANUEL] Minimum {min_points} points requis "
                      f"(actuellement {n})")

        # Z — annuler dernier point
        if key == ord('z') or key == ord('Z'):
            if _state["img_pts"]:
                removed_fp = _state["field_pts"].pop()
                _state["img_pts"].pop()
                _state["mode"] = "select"
                _state["selected_key"] = None
                _state["next_field"] = None
                print(f"[MANUEL] Annulé : ({removed_fp[0]:.1f},{removed_fp[1]:.1f})")
            continue

        # Touches de sélection de point terrain
        k = chr(key) if 32 <= key < 128 else None
        if k and k in MANUAL_FIELD_POINTS and _state["mode"] == "select":
            fp_coords, fp_label = MANUAL_FIELD_POINTS[k]
            _state["next_field"]   = fp_coords
            _state["selected_key"] = k
            _state["mode"]         = "click"
            print(f"[MANUEL] → Cliquez sur : {fp_label} "
                  f"({fp_coords[0]:.1f}, {fp_coords[1]:.1f})")

    cv2.destroyWindow(WIN)
    return result if result else (None, None)


def _mouse_cb(event, x, y, flags, param):
    """Callback souris : enregistre le clic quand un point terrain est sélectionné."""
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if _state["mode"] != "click" or _state["next_field"] is None:
        print("[MANUEL] Choisissez d'abord un point terrain (touche 1-9/0/a)")
        return

    scale = _state["scale"]
    # Remettre à l'échelle originale
    ix = x / scale
    iy = y / scale

    _state["img_pts"].append([ix, iy])
    _state["field_pts"].append(_state["next_field"])

    fp = _state["next_field"]
    print(f"[MANUEL] ✓ Point {len(_state['img_pts'])} : "
          f"image=({ix:.0f},{iy:.0f}) → "
          f"terrain=({fp[0]:.1f},{fp[1]:.1f})")

    # Retour en mode sélection
    _state["mode"]         = "select"
    _state["next_field"]   = None
    _state["selected_key"] = None
    _print_menu()


def _render(frame_orig, scale, disp_w, disp_h, min_points):
    """Construit le frame d'affichage avec overlay complet."""
    disp = cv2.resize(frame_orig, (disp_w, disp_h),
                      interpolation=cv2.INTER_LINEAR).copy()
    scale_v = scale

    n_pts = len(_state["img_pts"])

    # ── Points déjà placés ────────────────────────────────────────────────
    for i, (ip, fp) in enumerate(zip(_state["img_pts"],
                                      _state["field_pts"])):
        px = int(ip[0] * scale_v)
        py = int(ip[1] * scale_v)
        cv2.circle(disp, (px, py), 8,  (0, 255, 0), -1)
        cv2.circle(disp, (px, py), 8,  (255, 255, 255), 2)
        label = f"({fp[0]:.0f},{fp[1]:.0f})"
        cv2.putText(disp, label, (px+10, py-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # Relier les points dans l'ordre
    if n_pts >= 2:
        for i in range(n_pts - 1):
            p1 = (int(_state["img_pts"][i][0]   * scale_v),
                  int(_state["img_pts"][i][1]   * scale_v))
            p2 = (int(_state["img_pts"][i+1][0] * scale_v),
                  int(_state["img_pts"][i+1][1] * scale_v))
            cv2.line(disp, p1, p2, (0, 200, 255), 1)

    # ── Prévisualisation de la projection en temps réel ───────────────────
    if n_pts >= 4:
        ip_arr = np.float32(_state["img_pts"])
        fp_arr = np.float32(_state["field_pts"])
        try:
            H_prev, _ = cv2.findHomography(ip_arr, fp_arr, cv2.RANSAC, 5.0)
            if H_prev is not None:
                Hi = np.linalg.inv(H_prev)
                corners = np.float32([
                    [0,0],[FIELD_W,0],[FIELD_W,FIELD_H],[0,FIELD_H]
                ]).reshape(-1,1,2)
                proj = cv2.perspectiveTransform(corners, Hi)
                proj_scaled = (proj * scale_v).astype(np.int32)
                cv2.polylines(disp, [proj_scaled], True, (0,128,255), 2)
                cv2.putText(disp, "Apercu terrain", 
                            (proj_scaled[0][0][0]+5, proj_scaled[0][0][1]-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,128,255), 2)
        except Exception:
            pass

    # ── Instructions overlay ──────────────────────────────────────────────
    overlay = disp.copy()
    cv2.rectangle(overlay, (0, 0), (420, 290), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, disp, 0.35, 0, disp)

    lines = [
        "CALIBRATION MANUELLE — TactiMind",
        "",
        "  1=CG-HG  2=CD-HD  3=CD-BD  4=CG-BD",
        "  5=Mil-H   6=Mil-B  7=Centre",
        "  8=SurfG-HG 9=SurfG-BG",
        "  0=SurfD-HD a=SurfD-BD",
        "",
    ]

    mode_line = ("→ Cliquez sur l'image"
                 if _state["mode"] == "click"
                 else "→ Choisissez un point (touche)")
    lines.append(mode_line)

    if _state["mode"] == "click" and _state["next_field"]:
        fp = _state["next_field"]
        lines.append(f"   Point : ({fp[0]:.0f}, {fp[1]:.0f})m")

    lines.append("")
    status_color = (0, 255, 0) if n_pts >= min_points else (0, 200, 255)
    lines.append(f"  Points : {n_pts}/{min_points} minimum")
    lines.append("  Z=annuler  ESPACE=valider  ESC=quitter")

    for i, line in enumerate(lines):
        color = (0, 220, 255) if i == 0 else (200, 200, 200)
        if "Points :" in line:
            color = status_color
        cv2.putText(disp, line, (10, 22 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)

    # ── Compteur en bas ───────────────────────────────────────────────────
    msg = (f"PRET — appuyez ESPACE ({n_pts} points)"
           if n_pts >= min_points
           else f"{n_pts}/{min_points} points — continuer")
    color = (0, 255, 0) if n_pts >= min_points else (0, 200, 255)
    cv2.putText(disp, msg, (10, disp_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    return disp


def _print_menu():
    print("\n  Points disponibles :")
    for k, (fp, label) in MANUAL_FIELD_POINTS.items():
        print(f"    [{k}] {label:<28} ({fp[0]:.1f}, {fp[1]:.1f})m")
    print("  Tapez une touche puis cliquez sur l'image.")