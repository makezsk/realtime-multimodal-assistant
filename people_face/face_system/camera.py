import cv2

from face_system.recognizer import FaceRecognizer
from face_system.utils import draw_recognition


class CameraRecognitionApp:
    def __init__(
        self,
        recognizer: FaceRecognizer,
        camera_index: int = 0,
        window_name: str = "Face Recognition",
        process_every: int = 5,
        width: int | None = 640,
        height: int | None = 480,
        mirror: bool = True,
    ):
        self.recognizer = recognizer
        self.camera_index = camera_index
        self.window_name = window_name
        self.process_every = max(1, process_every)
        self.width = width
        self.height = height
        self.mirror = mirror

    def run(self) -> None:
        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}.")
        if self.width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        try:
            frame_index = 0
            last_results = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Could not read frame from camera.")
                if self.mirror:
                    frame = cv2.flip(frame, 1)

                if frame_index % self.process_every == 0:
                    last_results = self.recognizer.recognize_frame(frame)
                frame_index += 1

                for result in last_results:
                    color = (0, 0, 255) if result.is_unknown else (0, 200, 0)
                    label = f"{result.user_name} {result.score:.2f}" if not result.is_unknown else "Unknown"
                    draw_recognition(frame, result.bbox, label, color)

                cv2.imshow(self.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()
