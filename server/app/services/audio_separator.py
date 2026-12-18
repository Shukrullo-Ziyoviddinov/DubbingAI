from pathlib import Path
from typing import Protocol


class AudioSeparator(Protocol):
    def separate_dialogue(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
