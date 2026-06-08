from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SystemConfig:
    data_dir: Path = Path("data")
    model_name: str = "buffalo_l"
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    det_size: tuple[int, int] = (640, 640)
    threshold: float = 0.45
    camera_index: int = 0
    process_every: int = 5
    frame_width: int = 640
    frame_height: int = 480
    mirror_camera: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "faces.sqlite3"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "faiss.index"

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / "embeddings.pkl"

    @property
    def model_root(self) -> Path:
        return self.data_dir / "models"
