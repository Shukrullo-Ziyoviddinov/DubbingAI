from pathlib import Path
from typing import Protocol


class AudioMixer(Protocol):
    def mix_background(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
