from pathlib import Path
from typing import Protocol


class VideoExport(Protocol):
    def export_video(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
