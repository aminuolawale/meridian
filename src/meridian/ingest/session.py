"""Scan a folder, classify frames, and group lights into channels (DESIGN §12.2:
'unsorted is fine')."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..io.frames import FrameInfo, is_fits, read_info

# Folders produced by other tools or by MERIDIAN itself; their contents are results, not raw data.
SKIP_DIRS = {"process", "processed", "pixstacked", "registered", "calibrated", "cache", "_trash_",
             "trash", "meridian_out", "truth", "output", "postprocess0", "_postprocess0", "masters_out"}

FILTER_ALIASES = {
    "l": "L", "lum": "L", "luminance": "L", "clear": "L",
    "r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B",
    "ha": "Ha", "h-alpha": "Ha", "halpha": "Ha", "h": "Ha",
    "oiii": "OIII", "o3": "OIII", "o": "OIII", "sii": "SII", "s2": "SII", "s": "SII",
}


def normalize_filter(name: str | None) -> str | None:
    if name is None:
        return None
    key = name.strip().lower().replace(" ", "")
    return FILTER_ALIASES.get(key, name.strip())


@dataclass
class LightGroup:
    name: str                      # "OSC" for one-shot colour, else the filter name
    lights: list[FrameInfo]
    bayer: str | None

    @property
    def filter(self) -> str | None:
        return None if self.name == "OSC" else self.name

    @property
    def shape(self) -> tuple[int, int]:
        return self.lights[0].shape

    @property
    def exptime(self) -> float | None:
        return Counter(f.exptime for f in self.lights).most_common(1)[0][0]


@dataclass
class Session:
    root: str
    groups: dict[str, LightGroup]
    bias: list[FrameInfo] = field(default_factory=list)
    darks: list[FrameInfo] = field(default_factory=list)
    flats: list[FrameInfo] = field(default_factory=list)
    darkflats: list[FrameInfo] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Session: {self.root}"]
        for g in self.groups.values():
            exps = Counter(f.exptime for f in g.lights)
            lines.append(f"  {g.name:<5} {len(g.lights):4d} lights  {g.shape[1]}x{g.shape[0]}  "
                         f"exp {dict(exps)}  {'Bayer ' + g.bayer if g.bayer else 'mono'}")
        for label, fr in (("bias", self.bias), ("darks", self.darks), ("flats", self.flats),
                          ("darkflats", self.darkflats)):
            if fr:
                n_master = sum(f.is_master for f in fr)
                lines.append(f"  {label:<9} {len(fr)} file(s){f' ({n_master} master)' if n_master else ''}")
        if self.skipped:
            lines.append(f"  skipped   {len(self.skipped)} file(s) (see run.json)")
        return "\n".join(lines)


def scan(root: str, exclude: tuple[str, ...] = ()) -> Session:
    infos: list[FrameInfo] = []
    skipped: list[tuple[str, str]] = []
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d.lower() not in SKIP_DIRS and not d.startswith(".")
                             and os.path.join(dirpath, d) not in exclude)
        for fn in sorted(filenames):
            path = os.path.join(dirpath, fn)
            if not is_fits(path):
                continue
            try:
                info = read_info(path)
            except Exception as e:  # unreadable files are reported, not fatal
                skipped.append((path, f"unreadable: {e}"))
                continue
            if info is None:
                skipped.append((path, "no 2-D image"))
                continue
            infos.append(info)

    lights = [i for i in infos if i.kind == "light"]
    for i in lights:
        if i.is_master:
            skipped.append((i.path, "integrated/master light (not a raw exposure)"))
    lights = [i for i in lights if not i.is_master]

    by_group: dict[str, list[FrameInfo]] = defaultdict(list)
    for i in lights:
        key = "OSC" if i.bayer else (normalize_filter(i.filter) or "L")
        by_group[key].append(i)

    groups: dict[str, LightGroup] = {}
    for key, frames in by_group.items():
        shape, _ = Counter((f.shape, f.binning) for f in frames).most_common(1)[0]
        keep = [f for f in frames if (f.shape, f.binning) == shape]
        for f in frames:
            if (f.shape, f.binning) != shape:
                skipped.append((f.path, f"shape/binning {f.shape}/{f.binning} differs from group {shape}"))
        bayers = Counter(f.bayer for f in keep)
        groups[key] = LightGroup(key, sorted(keep, key=lambda f: (f.date_obs is None, f.date_obs, f.path)),
                                 bayers.most_common(1)[0][0])

    def of(kind: str) -> list[FrameInfo]:
        return [i for i in infos if i.kind == kind]

    return Session(root, groups, of("bias"), of("dark"), of("flat"), of("darkflat"), skipped)
