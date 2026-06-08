from face_system.models import RecognitionResult
from face_system.vector_store import FaissVectorStore


class FaceRecognizer:
    def __init__(self, engine, vector_store: FaissVectorStore, threshold: float = 0.45):
        self.engine = engine
        self.vector_store = vector_store
        self.threshold = threshold

    def recognize_frame(self, frame) -> list[RecognitionResult]:
        results: list[RecognitionResult] = []
        for face in self.engine.extract_faces(frame):
            match = self.vector_store.search(face.embedding, self.threshold)
            if match is None:
                results.append(
                    RecognitionResult(
                        bbox=face.bbox,
                        user_name="Unknown",
                        score=0.0,
                        is_unknown=True,
                        det_score=face.det_score,
                    )
                )
            else:
                results.append(
                    RecognitionResult(
                        bbox=face.bbox,
                        user_name=match.user_name,
                        score=match.score,
                        is_unknown=False,
                        det_score=face.det_score,
                        embedding_id=match.embedding_id,
                    )
                )
        return results
