from pathlib import Path
from typing import Protocol


class FrameExtractor(Protocol):
    def select_frames(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
