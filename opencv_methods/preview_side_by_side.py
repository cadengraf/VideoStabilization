import cv2


LEFT_VIDEO = "peepo_video3.mp4"
RIGHT_VIDEO = "jetson_stabilized.mp4"
OUTPUT_VIDEO = "side_by_side_preview.mp4"

LEFT_LABEL = "original"
RIGHT_LABEL = "stabilized"

SHOW_PREVIEW = True
WRITE_OUTPUT = True
MAX_PREVIEW_WIDTH = 1600


def add_label(frame, text):
    labeled = frame.copy()
    cv2.putText(
        labeled,
        text,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2,
    )
    return labeled


def resize_to_match(frame, size):
    width, height = size
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def main():
    left = cv2.VideoCapture(LEFT_VIDEO)
    right = cv2.VideoCapture(RIGHT_VIDEO)
    if not left.isOpened():
        raise RuntimeError(f"Could not open {LEFT_VIDEO!r}")
    if not right.isOpened():
        raise RuntimeError(f"Could not open {RIGHT_VIDEO!r}")

    fps = left.get(cv2.CAP_PROP_FPS) or right.get(cv2.CAP_PROP_FPS) or 30
    width = int(left.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(left.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None

    if WRITE_OUTPUT:
        writer = cv2.VideoWriter(
            OUTPUT_VIDEO,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width * 2, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not write {OUTPUT_VIDEO!r}")

    print(f"Comparing {LEFT_VIDEO!r} and {RIGHT_VIDEO!r}")
    print(f"Writing side-by-side preview to {OUTPUT_VIDEO!r}")
    print("Press q or Esc to quit preview.")

    while True:
        left_ok, left_frame = left.read()
        right_ok, right_frame = right.read()
        if not left_ok or not right_ok:
            break

        right_frame = resize_to_match(right_frame, (width, height))
        combined = cv2.hconcat(
            [
                add_label(left_frame, LEFT_LABEL),
                add_label(right_frame, RIGHT_LABEL),
            ]
        )

        if writer is not None:
            writer.write(combined)

        if SHOW_PREVIEW:
            preview = combined
            if preview.shape[1] > MAX_PREVIEW_WIDTH:
                scale = MAX_PREVIEW_WIDTH / preview.shape[1]
                preview = cv2.resize(
                    preview,
                    (MAX_PREVIEW_WIDTH, int(preview.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow("original | stabilized", preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    left.release()
    right.release()
    if writer is not None:
        writer.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
