from pathlib import Path
from typing import Protocol


class Transcription(Protocol):
    def transcribe(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
