import argparse
from pathlib import Path

from face_system.camera import CameraRecognitionApp
from face_system.config import SystemConfig
from face_system.system import FaceSystem
from face_system.vector_store import FaissVectorStore


def build_config(args) -> SystemConfig:
    det_size = tuple(int(part) for part in args.det_size.split("x"))
    if len(det_size) != 2:
        raise ValueError("--det-size must look like 640x640")
    return SystemConfig(
        data_dir=Path(args.data_dir),
        model_name=args.model,
        det_size=(det_size[0], det_size[1]),
        threshold=args.threshold,
        camera_index=args.camera,
        process_every=args.process_every,
        frame_width=args.width,
        frame_height=args.height,
        mirror_camera=not args.no_mirror,
    )


def command_register(args) -> None:
    config = build_config(args)
    system = FaceSystem.from_config(config)
    result = system.register(args.name, args.images, replace=args.replace)
    print(f"Registered {result.added_count} image(s) for {result.user_name}.")
    if result.skipped_images:
        print("Skipped images:")
        for image_path in result.skipped_images:
            print(f"  {image_path}")


def command_recognize(args) -> None:
    config = build_config(args)
    system = FaceSystem.from_config(config)
    CameraRecognitionApp(
        system.recognizer,
        camera_index=config.camera_index,
        process_every=config.process_every,
        width=config.frame_width,
        height=config.frame_height,
        mirror=config.mirror_camera,
    ).run()


def command_list_users(args) -> None:
    config = build_config(args)
    system = FaceSystem.from_config(config, engine=NullEngine())
    users = system.list_users()
    if not users:
        print("No registered users.")
        return
    for user in users:
        print(f"{user.id}\t{user.name}")


def command_rebuild_index(args) -> None:
    config = build_config(args)
    vector_store = FaissVectorStore(config.index_path, config.metadata_path)
    system = FaceSystem.from_config(config, engine=NullEngine())
    system.rebuild_index()
    vector_store.load()
    print(f"Rebuilt FAISS index with {vector_store.index.ntotal} embedding(s).")


def command_delete_user(args) -> None:
    config = build_config(args)
    system = FaceSystem.from_config(config, engine=NullEngine())
    deleted = system.delete_user(args.name)
    if deleted:
        print(f"Deleted user {args.name} and rebuilt FAISS index.")
    else:
        print(f"User not found: {args.name}")


class NullEngine:
    def extract_faces(self, image):
        return []


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local InsightFace + OpenCV + FAISS face system")
    parser.add_argument("--data-dir", default="data", help="Directory for SQLite, FAISS index, and metadata.")
    parser.add_argument("--threshold", type=float, default=0.45, help="Cosine similarity threshold for known faces.")
    parser.add_argument("--model", default="buffalo_l", help="InsightFace model pack name.")
    parser.add_argument("--det-size", default="640x640", help="Detector input size, for example 640x640.")
    parser.add_argument("--camera", type=int, default=SystemConfig.camera_index, help="OpenCV camera index.")
    parser.add_argument("--process-every", type=int, default=SystemConfig.process_every, help="Run recognition every N frames.")
    parser.add_argument("--width", type=int, default=SystemConfig.frame_width, help="Requested camera frame width.")
    parser.add_argument("--height", type=int, default=SystemConfig.frame_height, help="Requested camera frame height.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirror-style camera preview.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    register = subparsers.add_parser("register", help="Register one user from one or more images.")
    register.add_argument("--name", required=True, help="User name to register or update.")
    register.add_argument("--images", required=True, nargs="+", help="Image paths for this user.")
    register.add_argument("--replace", action="store_true", help="Replace existing embeddings for this user.")
    register.set_defaults(func=command_register)

    recognize = subparsers.add_parser("recognize", help="Run real-time camera recognition.")
    recognize.add_argument("--camera", type=int, default=argparse.SUPPRESS, help="OpenCV camera index.")
    recognize.add_argument("--threshold", type=float, default=argparse.SUPPRESS, help="Cosine similarity threshold.")
    recognize.add_argument("--det-size", default=argparse.SUPPRESS, help="Detector input size, for example 320x320.")
    recognize.add_argument("--process-every", type=int, default=argparse.SUPPRESS, help="Run recognition every N frames.")
    recognize.add_argument("--width", type=int, default=argparse.SUPPRESS, help="Requested camera frame width.")
    recognize.add_argument("--height", type=int, default=argparse.SUPPRESS, help="Requested camera frame height.")
    recognize.add_argument("--no-mirror", action="store_true", default=argparse.SUPPRESS, help="Disable mirror-style camera preview.")
    recognize.set_defaults(func=command_recognize)

    list_users = subparsers.add_parser("list-users", help="List registered users.")
    list_users.set_defaults(func=command_list_users)

    rebuild = subparsers.add_parser("rebuild-index", help="Rebuild FAISS index from SQLite embeddings.")
    rebuild.set_defaults(func=command_rebuild_index)

    delete_user = subparsers.add_parser("delete-user", help="Delete one registered user and all embeddings.")
    delete_user.add_argument("--name", required=True, help="User name to delete.")
    delete_user.set_defaults(func=command_delete_user)

    return parser


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
