"""Replace an on-disk text result without exposing an incomplete file to readers."""

import io
import os
import stat
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from emhass import state_files


def _replace(
    source: Path, destination: Path, before_replace: Callable[[], None] | None = None
) -> None:
    """``os.replace``; on Windows retry briefly while a reader holds the destination open.

    ``before_replace`` runs before every attempt, so a refusal also covers the retries."""
    for attempt in range(10):
        if before_replace is not None:
            before_replace()
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if sys.platform != "win32" or attempt == 9:
                raise
            time.sleep(0.05)


def atomic_write(
    path: Path,
    write: Callable[[TextIO], None],
    before_replace: Callable[[], None] | None = None,
) -> None:
    """Stage a complete text file beside its destination, then replace it atomically.

    Unique temporary names allow concurrent writers. The caller must separately
    coordinate which writer is entitled to publish the latest result.

    The staging file is created with a plain ``open`` so it gets the permissions
    the destination would have had before (``0o666`` minus the umask), not the
    owner-only ``0o600`` of ``tempfile``: other containers or users that read
    the shared data folder keep working. When the destination already exists its
    permission bits are carried over, as an in-place rewrite would have kept them.
    A symlinked destination stays a symlink: its target is the file replaced.

    ``before_replace`` is called just before the destination is replaced (before each
    retry on Windows); raising from it leaves the destination as it was.
    """
    # The private folder of a shared layout (state_files): never through a link
    if state_files.writes_without_following(path):
        buffer = io.StringIO(newline="")
        write(buffer)
        if before_replace is not None:
            before_replace()
        state_files.replace_whole_sync(path, buffer.getvalue().encode("utf-8"))
        return
    # Outside the private folder: through the opened folder, never landing in the
    # private folder whatever is swapped meanwhile (state_files)
    if state_files.guards_outside_writes(path):
        buffer = io.StringIO(newline="")
        write(buffer)
        if before_replace is not None:
            before_replace()
        state_files.replace_outside_private(
            path, buffer.getvalue().encode("utf-8"), keep_owner=False
        )
        return
    # Replace what a symlink points to, not the link: an in-place rewrite followed it,
    # and utils.replace_file does the same.
    target = Path(os.path.realpath(path))
    state_files.check_link_target(path, target)  # never into the private folder from outside
    path = target
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8", newline="") as stream:
            write(stream)
        try:
            os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        except FileNotFoundError:
            pass  # new file: keep the umask-derived default
        _replace(temporary, path, before_replace)
    finally:
        temporary.unlink(missing_ok=True)
