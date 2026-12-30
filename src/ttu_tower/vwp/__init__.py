"""VAD wind profiles from a nearby WSR-88D: a one-time download, the table read from it, and its quality measures."""
from ttu_tower.vwp.quality import QualityFilter, with_quality
from ttu_tower.vwp.store import load_vwp

__all__ = ["QualityFilter", "load_vwp", "with_quality"]
