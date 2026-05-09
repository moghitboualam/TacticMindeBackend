import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
def generate_reports(df, heatmap, width, height, report_dir, poss_pct):
    hm = cv2.GaussianBlur(heatmap, (51,51), 0)
    if hm.max() > 0:
        hm = hm / hm.max()
    plt.figure(figsize=(12,7))
    plt.imshow(hm, cmap="hot", aspect="auto")
    plt.title("Heatmap positions joueurs"); plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir,"heatmap.png"), dpi=150)
    plt.close()

    if poss_pct:
        fig, ax = plt.subplots(figsize=(6,6))
        ax.pie(list(poss_pct.values()), labels=list(poss_pct.keys()),
               autopct="%1.1f%%", colors=["#FF6B35","#4ECDC4","#FFD93D"])
        ax.set_title("Possession par équipe")
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir,"possession.png"), dpi=150)
        plt.close()

    df_a = df[df["is_warmup"]==False]
    if df_a.empty:
        return
    summary = df_a.groupby(["track_id","team"]).agg(
        distance_totale=("distance_m","max"),
        vitesse_max=("speed_kmh","max"),
        vitesse_moy=("speed_kmh","mean"),
        nb_frames=("frame","count"),
    ).reset_index()
    summary = summary[summary["nb_frames"] > 25]
    if summary.empty:
        return

    lbl = summary.apply(
        lambda r: f"{r['track_id']}\n({r['team'][:1].upper()})", axis=1)

    for col, title, color, fmt, fname in [
        ("distance_totale","Distance (m)","#2196F3","%.0f","distance.png"),
        ("vitesse_max","Vitesse max (km/h)","#FF5722","%.1f","vitesse_max.png"),
    ]:
        fig, ax = plt.subplots(figsize=(max(8, len(summary)*0.9), 5))
        bars = ax.bar(lbl, summary[col], color=color,
                      edgecolor="white", linewidth=0.8)
        ax.bar_label(bars, fmt=fmt, padding=3, fontsize=8)
        ax.set_title(title+" par joueur")
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, fname), dpi=150)
        plt.close()

    print("\n"+"="*65)
    print("  RÉCAPITULATIF FINAL")
    print("="*65)
    print(f"{'ID':>4}  {'Équipe':>8}  {'Dist(m)':>9}  {'Vmax':>8}  {'Vmoy':>8}")
    print("-"*65)
    for _, r in summary.iterrows():
        print(f"{int(r['track_id']):>4}  {str(r['team']):>8}  "
              f"{r['distance_totale']:>9.1f}  "
              f"{r['vitesse_max']:>8.1f}  {r['vitesse_moy']:>8.1f}")
    print("="*65)
    if poss_pct:
        print("\nPossession :")
        for t, p in poss_pct.items():
            print(f"  {t}: {p}%")
    print()
