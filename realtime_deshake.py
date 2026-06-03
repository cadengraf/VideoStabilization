import subprocess


SOURCE = "/dev/video0"
WIDTH = 640
HEIGHT = 480
FPS = 30

RX = 16
RY = 16
EDGE = "clamp"
BLOCKSIZE = 8
CONTRAST = 125
SEARCH = "less"


def main():
    filter_graph = (
        "split=2[raw][stab];"
        f"[stab]deshake=rx={RX}:ry={RY}:edge={EDGE}:"
        f"blocksize={BLOCKSIZE}:contrast={CONTRAST}:search={SEARCH}[stable];"
        "[raw][stable]hstack=inputs=2"
    )

    command = [
        "ffplay",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
        "-framedrop",
        "-f",
        "v4l2",
        "-framerate",
        str(FPS),
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-i",
        SOURCE,
        "-vf",
        filter_graph,
    ]

    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
