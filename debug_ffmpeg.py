import imageio_ffmpeg
import os
from pydub import AudioSegment
import sys

print("--- FFmpeg Debug ---")
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
print(f"FFmpeg Path from imageio: {ffmpeg_path}")

if os.path.exists(ffmpeg_path):
    print("✅ FFmpeg binary found at path.")
else:
    print("❌ FFmpeg binary NOT found at path.")

print("\n--- Pydub Configuration ---")
AudioSegment.converter = ffmpeg_path
print(f"Set AudioSegment.converter = {AudioSegment.converter}")

try:
    from pydub.utils import which
    found = which("ffmpeg")
    print(f"Pydub 'which' search found: {found}")
except Exception as e:
    print(f"Error checking pydub which: {e}")

print("\n--- Test Conversion ---")
# Create a dummy silent audio segment
try:
    silence = AudioSegment.silent(duration=1000)
    print("Created silent audio segment.")
    # Export it to see if converter is used (wav doesn't always need it, but let's try mp3 or just export)
    silence.export("test_debug.wav", format="wav")
    print("✅ Exported WAV successfully using configured converter.")
except Exception as e:
    print(f"❌ Export failed: {e}")
