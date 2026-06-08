import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from face_system.models import EmbeddingRecord, UserRecord
from face_system.utils import ensure_parent, normalize_embedding


class SQLiteFaceDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        ensure_parent(self.path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embeddings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        embedding BLOB NOT NULL,
                        image_path TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                    )
                    """
                )

    def upsert_user(self, name: str) -> int:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("User name cannot be empty.")
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO users(name) VALUES (?)
                    ON CONFLICT(name) DO UPDATE SET updated_at = CURRENT_TIMESTAMP
                    """,
                    (clean_name,),
                )
                row = connection.execute("SELECT id FROM users WHERE name = ?", (clean_name,)).fetchone()
        return int(row["id"])

    def list_users(self) -> list[UserRecord]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT id, name FROM users ORDER BY name").fetchall()
        return [UserRecord(id=int(row["id"]), name=str(row["name"])) for row in rows]

    def add_embedding(self, user_id: int, embedding: np.ndarray, image_path: str | Path) -> int:
        vector = normalize_embedding(embedding)
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    "INSERT INTO embeddings(user_id, embedding, image_path) VALUES (?, ?, ?)",
                    (int(user_id), vector.tobytes(), str(image_path)),
                )
                connection.execute("UPDATE users SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (int(user_id),))
                return int(cursor.lastrowid)

    def replace_user_embeddings(self, user_id: int, embeddings: list[tuple[np.ndarray, str | Path]]) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("DELETE FROM embeddings WHERE user_id = ?", (int(user_id),))
                for embedding, image_path in embeddings:
                    vector = normalize_embedding(embedding)
                    connection.execute(
                        "INSERT INTO embeddings(user_id, embedding, image_path) VALUES (?, ?, ?)",
                        (int(user_id), vector.tobytes(), str(image_path)),
                    )
                connection.execute("UPDATE users SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (int(user_id),))

    def delete_user(self, name: str) -> bool:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("User name cannot be empty.")
        with closing(self._connect()) as connection:
            with connection:
                row = connection.execute("SELECT id FROM users WHERE name = ?", (clean_name,)).fetchone()
                if row is None:
                    return False
                user_id = int(row["id"])
                connection.execute("DELETE FROM embeddings WHERE user_id = ?", (user_id,))
                connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
                return True

    def list_embeddings(self) -> list[EmbeddingRecord]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT e.id, e.user_id, u.name AS user_name, e.embedding, e.image_path
                FROM embeddings e
                JOIN users u ON u.id = e.user_id
                ORDER BY e.id
                """
            ).fetchall()
        return [
            EmbeddingRecord(
                id=int(row["id"]),
                user_id=int(row["user_id"]),
                user_name=str(row["user_name"]),
                embedding=np.frombuffer(row["embedding"], dtype=np.float32).copy(),
                image_path=str(row["image_path"]),
            )
            for row in rows
        ]
