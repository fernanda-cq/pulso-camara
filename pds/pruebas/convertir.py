# Convierte dedo.mov (HEVC) a video.mp4 (H.264)
import subprocess
import imageio_ffmpeg

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run(
    [ffmpeg, "-i", "videos/dedo.mov", "-c:v", "libx264", "-crf", "18", "-an", "videos/video.mp4"],
    check=True,
)
print("listo")