"""Level specifications.

A *level* identifies a geographic granularity in the hierarchy. It is the pair
``(unit, depth)``:

* ``unit``  -- the base geographic unit: ``"Block"``, ``"BlockGroup"``,
  ``"Tract"``, ``"PlanningArea"`` (the district's planning areas, see
  ``loaders.planning_areas``), or ``"attendance_area"``.
* ``depth`` -- the aggregation depth, where ``0`` is the finest (one node per
  unit) and larger numbers are coarser aggregated graphs, each coarsened from
  the one before it.

The string form is ``"<unit>_<depth>"`` (e.g. ``"BlockGroup_0"``,
``"Block_2"``). This is the single source of truth for parsing/formatting level
names, which the legacy code scattered across modules and frequently
hardcoded. Switching levels is now purely a matter of naming a different
``LevelSpec`` -- no manual file edits.

A *named* level puts a token from ``NAMED_LEVELS`` in place of the integer
depth. Its nodes are a fixed external membership over the unit's base graph,
not a KaHIP coarsening of the level before it. ``Block_PA`` is the district's
planning areas approximated by whole Census blocks
(``optimization/data/planning_areas.py``). Its unit is still ``Block``, so
its zonings stay keyed by Census block ids like every other Block level.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering

# Recognized base units. ``attendance_area`` is supported for parsing parity
# with the legacy data. Census Block, BlockGroup, and Tract and the district's
# PlanningArea are active units.
KNOWN_UNITS = ("BlockGroup", "Block", "Tract", "PlanningArea", "attendance_area")

# Requested graph sizes include school nodes, which remain singleton vertices.
# KaHIP may return fewer nonempty partitions, so these are upper targets.
LEVEL_NODE_TARGETS = {
    "Block": {1: 3000, 2: 1200, 3: 579, 4: 250},
    "BlockGroup": {1: 250, 2: 125},
    "Tract": {},
    # 276 planning areas are already about as coarse as Block_4 and
    # BlockGroup_1 (250 nodes), and the district draws its lines on them, so
    # they are only solved whole.
    "PlanningArea": {},
}

# Named levels, ``{unit: {token: description}}``. Each is built from its
# unit's base graph (depth 0) by a fixed membership rather than by KaHIP.
NAMED_LEVELS = {
    "Block": {"PA": "district planning areas approximated by Census blocks"},
}


@total_ordering
@dataclass(frozen=True)
class LevelSpec:
    """An immutable ``(unit, depth)`` granularity identifier.

    ``depth`` is a non-negative integer or a ``NAMED_LEVELS`` token.
    """

    unit: str
    depth: int | str

    def __post_init__(self) -> None:
        if self.unit not in KNOWN_UNITS:
            raise ValueError(
                f"Unknown unit {self.unit!r}; expected one of {KNOWN_UNITS}."
            )
        if isinstance(self.depth, str):
            if self.depth not in NAMED_LEVELS.get(self.unit, {}):
                raise ValueError(
                    f"Unknown named level {self.unit}_{self.depth}; {self.unit} "
                    f"has {sorted(NAMED_LEVELS.get(self.unit, {}))}."
                )
        elif isinstance(self.depth, bool) or not isinstance(self.depth, int):
            raise ValueError(f"depth must be an integer, got {self.depth!r}.")
        elif self.depth < 0:
            raise ValueError(f"depth must be >= 0, got {self.depth}.")

    def _sort_key(self) -> tuple:
        # Integer depths in order, then named levels by token.
        if self.is_named:
            return (self.unit, 1, 0, self.depth)
        return (self.unit, 0, self.depth, "")

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, LevelSpec):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    # ------------------------------------------------------------------ #
    # parsing / formatting
    # ------------------------------------------------------------------ #
    @classmethod
    def parse(cls, value: "str | LevelSpec") -> "LevelSpec":
        """Parse a ``"<unit>_<depth>"`` string (or pass through a LevelSpec)."""
        if isinstance(value, LevelSpec):
            return value
        if not isinstance(value, str):
            raise TypeError(f"Cannot parse level from {type(value).__name__}.")
        # Units may themselves contain underscores (attendance_area), so split
        # off only the trailing depth component.
        unit, _, depth = value.rpartition("_")
        if unit and depth in NAMED_LEVELS.get(unit, {}):
            return cls(unit=unit, depth=depth)
        if not unit or not depth.isdigit():
            raise ValueError(
                f"Malformed level {value!r}; expected '<unit>_<depth>', "
                f"e.g. 'BlockGroup_0'."
            )
        return cls(unit=unit, depth=int(depth))

    def __str__(self) -> str:
        return f"{self.unit}_{self.depth}"

    @property
    def name(self) -> str:
        return str(self)

    @property
    def filename(self) -> str:
        """Pickle filename for this level's cached graph."""
        return f"{self}.pickle"

    @property
    def is_base(self) -> bool:
        """True if this is the finest (depth 0) graph for its unit."""
        return self.depth == 0

    @property
    def is_named(self) -> bool:
        """True for a ``NAMED_LEVELS`` level such as ``Block_PA``."""
        return isinstance(self.depth, str)

    def parent(self) -> "LevelSpec":
        """The level this one is built from.

        The next finer depth, or the unit's base graph for a named level.
        """
        if self.is_named:
            return LevelSpec(self.unit, 0)
        if self.is_base:
            raise ValueError("Base level has no parent level within its unit.")
        return LevelSpec(self.unit, self.depth - 1)


def is_predefined(level: "str | LevelSpec") -> bool:
    """Whether the hierarchy can build ``level``."""
    level = LevelSpec.parse(level)
    return (
        level.is_base
        or level.is_named
        or level.depth in LEVEL_NODE_TARGETS.get(level.unit, {})
    )


def level_unit(value: "str | LevelSpec") -> str:
    """The unit of a level name, for readers that need nothing else.

    Saved zonings are keyed by their unit's base ids, so a reader that only
    looks up those ids also accepts level names this hierarchy no longer
    defines, such as the retired fractional ``Block_0.5``.
    """
    if isinstance(value, LevelSpec):
        return value.unit
    unit = str(value).rpartition("_")[0]
    if unit not in KNOWN_UNITS:
        raise ValueError(f"Malformed level {value!r}; expected '<unit>_<depth>'.")
    return unit
