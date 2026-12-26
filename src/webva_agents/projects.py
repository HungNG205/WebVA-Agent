"""Local project registry. Only asset settings and report references live here."""
from contextlib import closing
from pathlib import Path
import hashlib
import sqlite3
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from .config import AssetProfile


class Project(BaseModel):
    project_id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[a-f0-9]{32}$")
    revision: int = Field(default=0, ge=0)
    asset: AssetProfile
    target: str = ""
    preset: str = ""
    exclusions: str = ""
    hosts: str = ""

    @field_validator("target")
    @classmethod
    def validate_target(cls, value):
        if value:
            url = urlsplit(value)
            if (url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "localhost")
                    or url.username is not None or url.query or url.fragment or url.port == 0):
                raise ValueError("URL phải là localhost, không chứa tài khoản, tham số hoặc fragment.")
        return value

    @property
    def label(self):
        return f"{self.asset.asset_name} · {self.project_id[:8]}"

    def folder(self, root: Path):
        return root / "projects" / self.project_id


def file_digest(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
        return digest.hexdigest()


class Registry:
    def __init__(self, root: Path):
        root.mkdir(exist_ok=True, parents=True)
        self.path = root / "projects.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT, version INTEGER, profile TEXT NOT NULL,
                    PRIMARY KEY(id,version)
                );
                CREATE TABLE IF NOT EXISTS legacy (
                    digest TEXT PRIMARY KEY, owner TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    project_revision INTEGER NOT NULL DEFAULT 0,
                    dataset_id TEXT NOT NULL DEFAULT '',
                    report_path TEXT NOT NULL DEFAULT '',
                    report_digest TEXT NOT NULL DEFAULT '',
                    run_status TEXT NOT NULL DEFAULT 'COMPLETED',
                    started_at TEXT NOT NULL DEFAULT '',
                    completed_at TEXT NOT NULL DEFAULT ''
                );
            """)

    def read(self):
        with closing(sqlite3.connect(self.path)) as db:
            projects = {pid: Project.model_validate_json(data) for pid,data in db.execute(
                "SELECT id,profile FROM profiles WHERE (id,version) IN "
                "(SELECT id,MAX(version) FROM profiles GROUP BY id) ORDER BY rowid DESC")}
            return projects, dict(db.execute("SELECT digest,owner FROM legacy"))

    def save(self, project: Project, *, attach=(), detach=()):
        if not project.asset.asset_name.strip():
            raise ValueError("Cần nhập tên hệ thống.")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            pid = project.project_id
            row = db.execute("SELECT version,profile FROM profiles WHERE id=? ORDER BY version DESC LIMIT 1",
                             (pid,)).fetchone()
            if (row[0] if row else 0) != project.revision:
                raise ValueError("Hồ sơ đã thay đổi. Tải lại trước khi lưu.")
            if not row or Project.model_validate_json(row[1]) != project:
                project = project.model_copy(update={"revision": project.revision + 1})
                db.execute("INSERT INTO profiles VALUES(?,?,?)", (pid, project.revision, project.model_dump_json()))
            for digest in detach:
                db.execute("DELETE FROM legacy WHERE digest=? AND owner=?", (digest,pid))
            for digest in attach:
                try:
                    db.execute("INSERT INTO legacy VALUES(?,?)", (digest,pid))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Báo cáo đã được gán. Hãy tải lại danh sách.") from exc
        return project

    def register_run(
        self,
        *,
        run_id: str,
        project_id: str,
        project_revision: int = 0,
        dataset_id: str = "",
        report_path: str | Path = "",
        run_status: str = "COMPLETED",
        started_at: str = "",
        completed_at: str = "",
    ) -> None:
        """Record an immutable run history entry linked to a specific project & revision."""
        if not run_id or not project_id:
            return
        rp_str = str(report_path) if report_path else ""
        digest = file_digest(report_path) if (rp_str and Path(rp_str).is_file()) else ""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, project_id, project_revision, dataset_id,
                    report_path, report_digest, run_status, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    project_id,
                    int(project_revision),
                    dataset_id,
                    rp_str,
                    digest,
                    run_status,
                    started_at,
                    completed_at,
                ),
            )

    def read_profile_version(self, project_id: str, revision: int) -> Project | None:
        """Load the exact historical Project profile snapshot saved at `(project_id, revision)`."""
        if not project_id or revision <= 0:
            return None
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT profile FROM profiles WHERE id = ? AND version = ?",
                (project_id, int(revision)),
            ).fetchone()
            return Project.model_validate_json(row[0]) if row else None

    def list_runs(self, project_id: str | None = None) -> list[dict[str, object]]:
        """Return registered run history rows ordered newest-first."""
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            if project_id:
                rows = db.execute(
                    "SELECT * FROM runs WHERE project_id = ? ORDER BY completed_at DESC, rowid DESC",
                    (project_id,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM runs ORDER BY completed_at DESC, rowid DESC"
                ).fetchall()
            return [dict(r) for r in rows]


def uploaded_log_name(source: Path, content: bytes, catalog: Path) -> Path:
    """Keep dataset identity independent of a random temporary directory."""
    name = source.name
    if not name or ":" in name or source.suffix.lower() != ".json":
        raise ValueError("Tên tệp không hợp lệ.")
    digest = hashlib.sha256(content).hexdigest()
    matches = [f for f in catalog.glob("*/*.json")
               if f.name == name and f.is_file() and file_digest(f) == digest]
    if len(matches) == 1:
        return Path(matches[0].parent.name) / name
    return Path("inputs") / name
