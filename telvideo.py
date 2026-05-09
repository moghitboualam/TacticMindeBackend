import os

url = "https://youtube.com/shorts/6sDd_CRjwIs?si=Dah2uP_nvDBiV42w"

# 1. Télécharger
download_cmd = (
    'yt-dlp -f "bestvideo[height<=720]+bestaudio/best[height<=720]" '
    '--merge-output-format mp4 '
    '-o "matchh.mp4" '
    f'"{url}"'
)

# 2. Décoder avec ffmpeg
ffmpeg_cmd = (
    'ffmpeg -y -i matchh.mp4 '
    '-vcodec libx264 '
    '-pix_fmt yuv420p '
    '-r 30 '
    '-acodec aac '
    '-ar 44100 '
    '-b:a 128k '
    '-movflags +faststart '
    'matchhh.mp4'
)

print("⬇️ Téléchargement...")
os.system(download_cmd)

print("🎬 Décodage vidéo...")
os.system(ffmpeg_cmd)

print("✅ Vidéo prête : matchhh.mp4")