from pathlib import Path
from typing import Protocol


class SpeakerDetection(Protocol):
    def assign_speakers(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
