"""Persistence layer: JSON state, image files, download invalidation.

On-disk layout (``DATA_DIR`` defaults to ``./instance``)::

    state.json
    uploads/<image_id>.r<revision>.png   # immutable, versioned per replacement
    downloads/<token>.zip                # stale zips are removed on every mutation

Crash-safety of photo replacement
----------------------------------
Image files are *never overwritten*.  A replacement first writes a brand-new
versioned file (``...r2.png``) and only then swaps ``state.json`` (atomic
``os.replace``) to point at it.  The state file is therefore the single commit
point: every reader either sees the old state referencing the old file or the
new state referencing the new file -- never a mismatched pair, even if the
process restarts mid-replacement.  Files no longer referenced by the state
(orphans, e.g. from a crash before cleanup) are garbage collected on startup
and after every replacement/reset.

The *download token* is the SHA-256 of the canonical JSON of the whole
state.  Any change to the roster, an image, a face box or a crop box changes
the token, so previously issued preview / download URLs stop working.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import uuid
from pathlib import Path

TRANSIENT_CROP_KEYS = {"status", "reason", "extra_names"}
TRANSIENT_FACE_KEYS = {"valid"}


def default_data_dir() -> Path:
    return Path(os.environ.get("YEARBOOK_DATA_DIR", Path(__file__).resolve().parent.parent / "instance"))


class Store:
    """File-backed store with a process-wide re-entrant write lock."""

    def __init__(self, data_dir: str | os.PathLike | None = None):
        self.data_dir = Path(data_dir) if data_dir else default_data_dir()
        self.uploads_dir = self.data_dir / "uploads"
        self.downloads_dir = self.data_dir / "downloads"
        self.state_path = self.data_dir / "state.json"
        self.lock = threading.RLock()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_files()
        # Heal any leftovers from a crash during a previous replacement.
        self.garbage_collect_images()

    def _migrate_legacy_files(self) -> None:
        """Upgrade pre-replacement data: ``<id>.png`` -> ``<id>.r1.png``.

        Older versions stored uploads without a revision and had no
        ``file``/``revision`` keys on image entries. Rename the files once and
        backfill the keys atomically so upgrades keep working.
        """
        if not self.state_path.exists():
            return
        state = self.load_state()
        changed = False
        for image in state.get("images", []):
            if image.get("file"):
                continue
            changed = True
            image_id = str(image["id"])
            legacy = self.uploads_dir / f"{Path(image_id).name}.png"
            image["revision"] = 1
            image["file"] = self.image_filename(image_id, 1)
            if legacy.exists():
                os.replace(legacy, self.uploads_dir / image["file"])
        if changed:
            self.save_state(state)

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @staticmethod
    def clean_state(state: dict) -> dict:
        """Strip annotation keys so only user-authored data is persisted."""
        state = copy.deepcopy(state)
        for image in state.get("images", []):
            for face in image.get("faces", []):
                for key in TRANSIENT_FACE_KEYS:
                    face.pop(key, None)
            for crop in image.get("crops", []):
                for key in TRANSIENT_CROP_KEYS:
                    crop.pop(key, None)
        return state

    def load_state(self) -> dict:
        if not self.state_path.exists():
            return {"roster": [], "images": []}
        with self.state_path.open("r", encoding="utf-8") as fh:
            state = json.load(fh)
        state.setdefault("roster", [])
        state.setdefault("images", [])
        return self.clean_state(state)

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        """Flush a directory entry so file creation/removal survives a crash."""
        try:
            fd = os.open(str(path), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    def save_state(self, state: dict) -> str:
        """Persist the state, invalidate old downloads, return new token."""
        with self.lock:
            state = self.clean_state(state)
            tmp = self.state_path.with_suffix(".json.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.state_path)
            self._fsync_dir(self.data_dir)
            self.invalidate_downloads()
            return self.calc_token(state)

    @staticmethod
    def calc_token(state: dict) -> str:
        canonical = json.dumps(Store.clean_state(state),
                               ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ #
    # downloads
    # ------------------------------------------------------------------ #
    def invalidate_downloads(self) -> None:
        """Remove every previously generated zip (old downloads die on change)."""
        for path in self.downloads_dir.glob("*.zip"):
            try:
                path.unlink()
            except OSError:
                pass

    def zip_path(self, token: str) -> Path:
        return self.downloads_dir / f"{token}.zip"

    # ------------------------------------------------------------------ #
    # image files (immutable, versioned; state.json is the single commit point)
    # ------------------------------------------------------------------ #
    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    def image_filename(self, image_id: str, revision: int) -> str:
        # ids are generated locally; keep the lookup confined to uploads_dir
        return f"{Path(image_id).name}.r{int(revision)}.png"

    def image_path(self, image_id: str, revision: int = 1) -> Path:
        return self.uploads_dir / self.image_filename(image_id, revision)

    def upload_path(self, image: dict) -> Path:
        """Path of the PNG backing an image entry (follows its revision)."""
        return self.uploads_dir / str(image["file"])

    def write_image_file(self, image_id: str, revision: int, blob: bytes) -> Path:
        """Write a brand-new immutable versioned PNG and flush it to disk.

        The target name is unique per revision, so an existing file means a
        real collision/failure rather than an overwrite.
        """
        path = self.image_path(image_id, revision)
        tmp = path.with_suffix(f".png.{uuid.uuid4().hex[:8]}.tmp")
        with tmp.open("wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        self._fsync_dir(self.uploads_dir)
        return path

    def garbage_collect_images(self) -> list[str]:
        """Delete uploads not referenced by the committed state.

        Runs at startup (crash recovery) and after replacements/resets.
        Returns the removed file names.  A missing state means nothing is
        referenced yet, so every uploaded file is an orphan.
        """
        if self.state_path.exists():
            state = self.load_state()
            referenced = {str(im.get("file")) for im in state.get("images", [])
                          if im.get("file")}
        else:
            referenced = set()
        removed: list[str] = []
        # Staged files from a failed/crashed write never become referenced.
        for pattern in ("*.png", "*.tmp"):
            for path in self.uploads_dir.glob(pattern):
                if pattern == "*.png" and path.name in referenced:
                    continue
                try:
                    path.unlink()
                    removed.append(path.name)
                except OSError:
                    pass
        if removed:
            self._fsync_dir(self.uploads_dir)
        return removed

    def clear_uploads(self) -> None:
        """Remove every uploaded PNG (used by the full reset endpoint)."""
        for path in self.uploads_dir.glob("*.png"):
            try:
                path.unlink()
            except OSError:
                pass
        self._fsync_dir(self.uploads_dir)

    def find_image(self, state: dict, image_id: str) -> dict | None:
        return next((im for im in state.get("images", []) if im["id"] == image_id), None)
