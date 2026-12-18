from pathlib import Path
from typing import Protocol


class Synchronization(Protocol):
    def align_speech(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
