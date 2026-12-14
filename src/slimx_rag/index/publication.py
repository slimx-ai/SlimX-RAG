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

from .signature import INDEX_BUILD_RECEIPT_FILENAME, deletion_directory


def deletion_record(directory: Path, doc_id: str) -> Path:
    if re.fullmatch("[0-9a-f]{64}", doc_id) is None:
        raise ValueError("Invalid deletion identity")
    return directory / doc_id


def is_deleted(directory: Path, doc_id: str) -> bool:
    try:
        deletion_record(directory, doc_id).lstat()
    except FileNotFoundError:
        return False
    return True


class LocalPublication:
    def __init__(self, index: Path, state: Path):
        self.files = (index, state, index.parent / INDEX_BUILD_RECEIPT_FILENAME)
        self.directory = index.parent / ".slimx-publication"
        self.pending = index.parent / ".slimx-publication.json"

    def prepare(self, instance_id: str | None, retiring: str | None = None) -> None:
        self.directory.mkdir(mode=0o700)
        present: dict[str, bool] = {}
        for i, path in enumerate(self.files):
            backup = self.directory / f"{i}.undo"
            try:
                backup.hardlink_to(path)
            except FileNotFoundError:
                present[str(path.absolute())] = False
                continue
            except OSError:
                # The state can be on a different volume, or links unavailable.
                shutil.copyfile(path, backup)
            present[str(path.absolute())] = True
        # Only a previously absent record can be created by this transaction.
        record = {"instance": instance_id, "present": present, "retiring": retiring}
        _atomic_write_text(self.pending, json.dumps(record))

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
        if not stat.S_ISREG(self.pending.lstat().st_mode):
            raise ValueError("Invalid publication marker")
        record = json.loads(self.pending.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("instance") != instance_id:
            raise ValueError("Publication generation changed")
        present = record.get("present")
        if not isinstance(present, dict) or list(present) != [str(p.absolute()) for p in self.files]:
            raise ValueError("Publication paths changed")
        for i, path in enumerate(self.files):
            backup = self.directory / f"{i}.undo"
            existed = present[str(path.absolute())]
            if existed is not backup.exists():
                raise ValueError("Invalid or missing publication backup")
            if not existed:
                path.unlink(missing_ok=True)
            else:
                _restore(backup, path)
        retiring = record.get("retiring")
        if retiring is not None:
            if not isinstance(retiring, str):
                raise ValueError("Invalid deletion identity")
            deletion_record(deletion_directory(self.pending), retiring).unlink(missing_ok=True)
        self.finish()
        return True

    def finish(self) -> None:
        # Removing the marker is the commit point. Cleanup cannot change the outcome.
        self.pending.unlink()
        self._try_cleanup()

    def _try_cleanup(self) -> None:
        try:
            if self.directory.exists() and not self.directory.is_symlink():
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
