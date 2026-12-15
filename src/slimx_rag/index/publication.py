"""Undo a local HTTP publication under the existing corpus lease.

All three writers replace files atomically. Hard links therefore pin the previous
bytes without copying the corpus. Never consume a backup during restoration: a
second interruption must leave exactly the same recovery operation available.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
from pathlib import Path

from slimx_rag.utils.commons import _atomic_write_lines, _atomic_write_text

from .signature import INDEX_BUILD_RECEIPT_FILENAME, INDEX_INSTANCE_ID_FILENAME, deletion_directory


def _sync(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _regular_file(path: Path) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ValueError("Invalid publication artifact")
    return True


def deletion_record(directory: Path, doc_id: str) -> Path:
    if directory.is_symlink() or re.fullmatch("[0-9a-f]{64}", doc_id) is None:
        raise ValueError("Invalid deletion identity")
    return directory / doc_id


def is_deleted(directory: Path, doc_id: str) -> bool:
    try:
        deletion_record(directory, doc_id).lstat()
    except FileNotFoundError:
        return False
    return True


def retired_ids(index: Path) -> set[str]:
    """Validate a restored ledger once per local backend load, never once per chunk."""
    directory = deletion_directory(index)
    try:
        mode = directory.lstat().st_mode
    except FileNotFoundError:
        return set()
    if not stat.S_ISDIR(mode):
        raise RuntimeError("Invalid deletion directory")
    retired = set()
    for entry in directory.iterdir():
        info = entry.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size or not re.fullmatch("[0-9a-f]{64}", entry.name):
            raise RuntimeError("Invalid deletion record")
        retired.add(entry.name)
    return retired


class LocalPublication:
    def __init__(self, index: Path, state: Path):
        self.files = (index, state, index.parent / INDEX_BUILD_RECEIPT_FILENAME)
        self.directory = index.parent / ".slimx-publication"
        self.pending = index.parent / ".slimx-publication.json"

    def _parents(self) -> dict[str, list[str | int | None]]:
        # Device numbers can change across remounts. Use the filesystem ID where available.
        parents: dict[str, list[str | int | None]] = {}
        for directory in {path.parent for path in self.files}:
            resolved = directory.resolve(strict=True)
            fsid = getattr(os.statvfs(resolved), "f_fsid", None) if hasattr(os, "statvfs") else None
            parents[str(directory.absolute())] = [str(resolved), resolved.stat().st_ino, fsid]
        return parents

    def prepare(self, instance_id: str | None, retiring: str | None = None) -> None:
        self.directory.mkdir(mode=0o700)
        for directory in {path.parent for path in self.files}:
            directory.mkdir(parents=True, exist_ok=True)
        parents = self._parents()
        present: dict[str, bool] = {}
        for i, path in enumerate(self.files):
            backup = self.directory / f"{i}.undo"
            present[str(path.absolute())] = _regular_file(path)
            if not present[str(path.absolute())]:
                continue
            try:
                backup.hardlink_to(path)
            except OSError:
                # The state can be on a different volume, or links unavailable.
                shutil.copyfile(path, backup)
            _sync(backup)
        _sync(self.directory)
        if instance_id is not None:
            _sync(self.pending.parent / INDEX_INSTANCE_ID_FILENAME)
        # Only a previously absent record can be created by this transaction.
        record = {"instance": instance_id, "present": present, "parents": parents, "retiring": retiring}
        _atomic_write_text(self.pending, json.dumps(record))
        _sync(self.pending)
        _sync(self.pending.parent)

    def has_pending(self) -> bool:
        # A dangling link or inaccessible marker is not proof of a commit.
        try:
            self.pending.lstat()
        except OSError as exc:
            return not isinstance(exc, FileNotFoundError)
        return True

    def recover(self, instance_id: str | None) -> bool:
        """Return whether the caller must discard its cached corpus."""
        if not self.has_pending():
            self._try_cleanup()
            return False
        if not stat.S_ISREG(self.pending.lstat().st_mode) or not stat.S_ISDIR(self.directory.lstat().st_mode):
            raise ValueError("Invalid publication marker")
        record = json.loads(self.pending.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("instance") != instance_id:
            raise ValueError("Publication generation changed")
        present = record.get("present")
        if not isinstance(present, dict) or list(present) != [str(p.absolute()) for p in self.files]:
            raise ValueError("Publication paths changed")
        if record.get("parents") != self._parents():
            raise ValueError("Unverified publication directories")
        retiring = record.get("retiring")
        if retiring is not None and not isinstance(retiring, str):
            raise ValueError("Invalid deletion identity")
        directory = deletion_directory(self.pending)
        record_path = deletion_record(directory, retiring) if retiring is not None else None
        backups = [self.directory / f"{i}.undo" for i in range(len(self.files))]
        for backup, existed in zip(backups, present.values(), strict=True):
            if existed is not _regular_file(backup):
                raise ValueError("Invalid or missing publication backup")
        for path, backup, existed in zip(self.files, backups, present.values(), strict=True):
            if existed:
                _restore(backup, path)
            else:
                path.unlink(missing_ok=True)
        if record_path is not None:
            record_path.unlink(missing_ok=True)
        self.finish(retiring)
        return True

    def finish(self, retiring: str | None = None) -> None:
        # Flush replacements (or the recovered snapshot) before committing by marker removal.
        for path in self.files:
            if _regular_file(path):
                _sync(path)
        if retiring is not None:
            record = deletion_record(deletion_directory(self.pending), retiring)
            if _regular_file(record):
                _sync(record)
            _sync(record.parent)
        for directory in {path.parent for path in self.files}:
            _sync(directory)
        self.pending.unlink()
        _sync(self.pending.parent)  # durable commit precedes discarding undo files
        self._try_cleanup(committed=True)

    def _try_cleanup(self, *, committed: bool = False) -> None:
        try:
            if self.directory.exists() and not self.directory.is_symlink():
                if not committed:
                    _sync(self.pending.parent)
                self.cleanup()
        except OSError as exc:
            # Retry inactive backup removal on the next lease, never undo a commit.
            logging.getLogger(__name__).warning("Publication cleanup deferred (%s)", type(exc).__name__)

    def cleanup(self) -> None:
        for i in range(len(self.files)):
            (self.directory / f"{i}.undo").unlink(missing_ok=True)
        self.directory.rmdir()


def _restore(backup: Path, path: Path) -> None:
    """Keep the original pinned until the entire publication has recovered."""
    staged = path.with_name(f".{path.name}.restore")
    original = backup.stat()

    def linked(name: Path) -> bool:
        try:
            return os.path.samestat(name.lstat(), original)
        except FileNotFoundError:
            return False

    try:
        if linked(path):
            return
        if not linked(staged):  # resume an interrupted link without consuming the backup
            try:
                staged.hardlink_to(backup)
            except OSError:
                # Cross-volume state, unsupported links or an unrelated staging name.
                with backup.open(encoding="utf-8") as lines:
                    _atomic_write_lines(path, lines)
                return
        staged.replace(path)
    finally:
        # A same-inode rename can succeed without removing the source name.
        if linked(staged):
            staged.unlink()
