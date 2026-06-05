from pathlib import Path
import subprocess

import cv2


SOURCE = "/dev/video0"
WIDTH = 640
HEIGHT = 480
FPS = 30
RECORD_SECONDS = 10

RECORD_FROM_CAMERA = True
INPUT_FILE = "input.mp4"
RAW_FILE = "vidstab_raw.mp4"
TRANSFORMS_FILE = "transforms.trf"
OUTPUT_FILE = "vidstab_output.mp4"
COMPARE_FILE = "vidstab_compare.mp4"

SHAKINESS = 5
ACCURACY = 10
SMOOTHING_FRAMES = 12
ZOOM_PERCENT = 6
SHOW_COMPARISON = True


def run(command):
    print(" ".join(command))
    subprocess.run(command, check=True)


def capture_camera():
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "v4l2",
            "-framerate",
            str(FPS),
            "-video_size",
            f"{WIDTH}x{HEIGHT}",
            "-i",
            SOURCE,
            "-t",
            str(RECORD_SECONDS),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            RAW_FILE,
        ]
    )


def detect_motion(input_file):
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-vf",
            (
                f"vidstabdetect=result={TRANSFORMS_FILE}:"
                f"shakiness={SHAKINESS}:accuracy={ACCURACY}"
            ),
            "-f",
            "null",
            "-",
        ]
    )


def stabilize(input_file):
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-vf",
            (
                f"vidstabtransform=input={TRANSFORMS_FILE}:"
                f"smoothing={SMOOTHING_FRAMES}:"
                f"zoom={ZOOM_PERCENT}:"
                "optzoom=0:crop=keep:interpol=bicubic"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "18",
            OUTPUT_FILE,
        ]
    )


def make_comparison(input_file):
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_file,
            "-i",
            OUTPUT_FILE,
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            COMPARE_FILE,
        ]
    )


def show_video(video_file):
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_file!r}")

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame.shape[1] > 1920:
            frame = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))

        cv2.imshow("vid.stab: raw | stabilized", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    input_file = RAW_FILE if RECORD_FROM_CAMERA else INPUT_FILE

    if RECORD_FROM_CAMERA:
        capture_camera()
    elif not Path(input_file).exists():
        raise FileNotFoundError(input_file)

    detect_motion(input_file)
    stabilize(input_file)
    make_comparison(input_file)

    if SHOW_COMPARISON:
        show_video(COMPARE_FILE)

    print(f"Wrote {OUTPUT_FILE}")
    print(f"Wrote {COMPARE_FILE}")


if __name__ == "__main__":
    main()
