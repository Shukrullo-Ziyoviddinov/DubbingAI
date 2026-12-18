from pathlib import Path
from typing import Protocol


class VoiceManager(Protocol):
    def assign_voices(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
