from pathlib import Path
from typing import Protocol


class QualityControl(Protocol):
    def check_quality(self, workspace: Path, manifest: Path) -> Path:
        """Return the updated job manifest path after this stage."""
        ...
