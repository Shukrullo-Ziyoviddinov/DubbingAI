from pathlib import Path
from typing import Protocol


class Tts(Protocol):
    def synthesize(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
