"""Multi-object tracker: my own association and lifecycle logic on top of SciPy's solver."""

from .config import APP, BASELINE, IMPROVED, TrackerConfig
from .tracker import Tracker, TrackOutput

__version__ = "1.0.0"
__all__ = ["APP", "BASELINE", "IMPROVED", "Tracker", "TrackerConfig", "TrackOutput", "__version__"]
