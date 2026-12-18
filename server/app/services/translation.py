from pathlib import Path
from typing import Protocol


class Translation(Protocol):
    def translate_dialogue(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
