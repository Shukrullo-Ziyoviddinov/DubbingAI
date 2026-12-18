from pathlib import Path
from typing import Protocol


class EmotionAnalysis(Protocol):
    def detect_emotions(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
