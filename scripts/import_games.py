# filepath: scripts/import_games.py
"""Manage community game packs and itch.io / HTML5 imports for the local GGA Observer.

Subcommands:
    sync-packs    Merge downloaded Kaggle packs (gga-practice-pack & gga-open-jam-games-test-set)
                  into data/assets/ and data/games.json without touching the 4 public games.
    add-html5     Import any local itch.io / standalone HTML5 game (.zip or directory) into
                  data/assets/Itch/<game_id>/ and register it in data/games.json.
    list          List all registered games grouped by split with entry-path verification.
    reset-public  Restore data/games.json from data/games.public.json (keeps files on disk).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = DATA_DIR / "assets"
GAMES_JSON = DATA_DIR / "games.json"
PUBLIC_BACKUP = DATA_DIR / "games.public.json"
PACKS_DIR = DATA_DIR / "_community_packs"

PRACTICE_DIR = PACKS_DIR / "gga-practice-pack"
OPEN_JAM_DIR = PACKS_DIR / "gga-open-jam-games-test-set"

PUBLIC_GAMES = frozenset({"asteroid_capitalist", "blarglike", "cavebots", "off_line"})
BROKEN_PRACTICE_GAMES = frozenset({"bounce_back", "pulsegrid", "a_dark_room"})

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("_", name.strip().lower()).strip("_")
    return slug or "custom_game"


def _load_registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_registry(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _copy_game_tree(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dst_dir)


def _ensure_public_backup() -> None:
    if not PUBLIC_BACKUP.is_file():
        shutil.copy2(GAMES_JSON, PUBLIC_BACKUP)


def _game_root_from_entry(entry: str, assets_root: Path) -> Path:
    """Return the top-level game directory inside assets_root (e.g. Genre/slug/web_build or Genre/slug)."""
    parts = Path(entry).parts
    if "web_build" in parts:
        cut = parts.index("web_build") + 1
    elif len(parts) >= 2:
        cut = 2
    else:
        cut = 1
    return assets_root.joinpath(*parts[:cut])


def _normalize_row(row: dict[str, Any], *, entry: str, split: str) -> dict[str, Any]:
    out = dict(row)
    out["entry"] = entry.replace("\\", "/")
    out["split"] = split
    out["published"] = bool(out.get("published", False))
    scoring = out.get("scoring")
    if isinstance(scoring, dict) and scoring.get("direction") not in ("maximize", "minimize"):
        out["scoring"] = None
    return out


def cmd_sync_packs(args: argparse.Namespace) -> int:
    _ensure_public_backup()
    public_reg = _load_registry(PUBLIC_BACKUP)
    cur_reg = _load_registry(GAMES_JSON)

    merged_games: dict[str, dict[str, Any]] = {}
    # Always preserve the 4 official public sample games verbatim first.
    for gid, row in public_reg.get("games", {}).items():
        merged_games[gid] = dict(row)
    # Also preserve any previously imported itch/custom games.
    for gid, row in cur_reg.get("games", {}).items():
        if gid not in merged_games and row.get("split") == "itch":
            merged_games[gid] = dict(row)

    added_practice: list[str] = []
    skipped_practice: list[str] = []
    added_jam: list[str] = []
    skipped_jam: list[str] = []

    # 1. Practice Pack (teddybrown414/gga-practice-pack)
    practice_json = PRACTICE_DIR / "games.json"
    if practice_json.is_file():
        preg = _load_registry(practice_json)
        p_assets = PRACTICE_DIR / "assets"
        for gid, row in preg.get("games", {}).items():
            if gid in PUBLIC_GAMES:
                skipped_practice.append(f"{gid} (public)")
                continue
            if not args.include_broken and gid in BROKEN_PRACTICE_GAMES:
                skipped_practice.append(f"{gid} (known broken)")
                continue
            src_entry_rel = row["entry"]
            src_root = _game_root_from_entry(src_entry_rel, p_assets)
            dst_rel = Path("PracticePack") / src_root.relative_to(p_assets)
            dst_root = ASSETS_DIR / dst_rel
            entry_sub = Path(src_entry_rel).relative_to(src_root.relative_to(p_assets))
            dst_entry_rel = (dst_rel / entry_sub).as_posix()
            if not (src_root / entry_sub).is_file():
                skipped_practice.append(f"{gid} (missing entry)")
                continue
            _copy_game_tree(src_root, dst_root)
            merged_games[gid] = _normalize_row(row, entry=dst_entry_rel, split="practice_pack")
            added_practice.append(gid)

    # 2. Open Jam Games Test Set (alexchilton/gga-open-jam-games-test-set)
    jam_json = OPEN_JAM_DIR / "data" / "extra_games" / "games_extra.json"
    if jam_json.is_file():
        jreg = _load_registry(jam_json)
        j_assets = OPEN_JAM_DIR / "data" / "extra_games"
        for gid, row in jreg.get("games", {}).items():
            if gid in PUBLIC_GAMES:
                skipped_jam.append(f"{gid} (duplicate of public)")
                continue
            if gid in merged_games:
                skipped_jam.append(f"{gid} (already present)")
                continue
            src_entry_rel = row["entry"]
            src_root = _game_root_from_entry(src_entry_rel, j_assets)
            dst_rel = Path("OpenJam") / src_root.relative_to(j_assets)
            dst_root = ASSETS_DIR / dst_rel
            entry_sub = Path(src_entry_rel).relative_to(src_root.relative_to(j_assets))
            dst_entry_rel = (dst_rel / entry_sub).as_posix()
            if not (src_root / entry_sub).is_file():
                skipped_jam.append(f"{gid} (missing entry)")
                continue
            _copy_game_tree(src_root, dst_root)
            merged_games[gid] = _normalize_row(row, entry=dst_entry_rel, split="open_jam")
            added_jam.append(gid)

    out_reg = {
        "comment": (
            "Local GGA Observer registry: official public sample games + community practice/jam packs + itch.io imports. "
            "Backup of original public-only registry is stored at data/games.public.json."
        ),
        "default_viewport": public_reg.get("default_viewport", [1600, 1000]),
        "default_minutes": public_reg.get("default_minutes", 10),
        "games": merged_games,
    }
    _save_registry(GAMES_JSON, out_reg)

    # Validate through the real GGA spec loader.
    sys.path.insert(0, str(DATA_DIR))
    from gga.spec import load_games

    loaded = load_games(GAMES_JSON)
    missing = [gid for gid, spec in loaded.items() if not spec.entry_path.is_file()]
    if missing:
        raise RuntimeError(f"Missing entry files after sync: {missing}")

    print(f"Synced {len(loaded)} total games into {GAMES_JSON}")
    print(f"  public        : {len(PUBLIC_GAMES)}")
    print(f"  practice_pack : {len(added_practice)} added (skipped: {skipped_practice})")
    print(f"  open_jam      : {len(added_jam)} added (skipped: {skipped_jam})")
    return 0


def _find_index_html(root: Path) -> Path:
    candidates = sorted(
        (p for p in root.rglob("index.html") if p.is_file() and "__MACOSX" not in p.parts),
        key=lambda p: (len(p.relative_to(root).parts), str(p)),
    )
    if not candidates:
        raise FileNotFoundError(f"No index.html found inside {root}")
    return candidates[0]


def cmd_add_html5(args: argparse.Namespace) -> int:
    _ensure_public_backup()
    src = Path(args.source).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    raw_id = args.id or src.stem
    game_id = _slugify(raw_id)
    if game_id in PUBLIC_GAMES:
        raise ValueError(f"Refusing to overwrite official public game {game_id!r}; pass --id <new_id>.")

    dst_root = ASSETS_DIR / "Itch" / game_id
    if dst_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Game folder already exists: {dst_root} (pass --overwrite to replace)")
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(dst_root)
    elif src.is_dir():
        shutil.copytree(src, dst_root, dirs_exist_ok=True)
    else:
        raise ValueError(f"Source must be a .zip file or directory, got {src}")

    index_path = _find_index_html(dst_root)
    entry_rel = index_path.relative_to(ASSETS_DIR).as_posix()

    reg = _load_registry(GAMES_JSON)
    title = args.title or game_id.replace("_", " ").title()
    entry_dict: dict[str, Any] = {
        "title": title,
        "genre": args.genre,
        "description": args.description,
        "controls": args.controls,
        "split": "itch",
        "published": False,
        "entry": entry_rel,
        "viewport": [int(args.width), int(args.height)],
        "scoring": None,
    }
    if args.full_viewport:
        entry_dict["full_viewport"] = True
        entry_dict["resize_on_load"] = True
    reg.setdefault("games", {})[game_id] = entry_dict
    _save_registry(GAMES_JSON, reg)

    sys.path.insert(0, str(DATA_DIR))
    from gga.spec import load_games

    spec = load_games(GAMES_JSON)[game_id]
    assert spec.entry_path.is_file(), f"Entry missing: {spec.entry_path}"
    print(f"Imported itch/HTML5 game '{game_id}' -> {spec.entry}")
    return 0


def cmd_list(_args: argparse.Namespace) -> int:
    sys.path.insert(0, str(DATA_DIR))
    from gga.spec import load_games

    games = load_games(GAMES_JSON)
    by_split: dict[str, list[tuple[str, str, bool]]] = {}
    for gid, spec in sorted(games.items()):
        by_split.setdefault(spec.split, []).append((gid, spec.genre, spec.entry_path.is_file()))
    print(f"Total registered games: {len(games)}")
    for split, items in sorted(by_split.items()):
        ok = sum(1 for _, _, exists in items if exists)
        print(f"\n[{split}] ({ok}/{len(items)} verified)")
        for gid, genre, exists in items:
            mark = "OK" if exists else "MISSING"
            print(f"  {mark:7s} {gid:28s} ({genre})")
    return 0


def cmd_reset_public(_args: argparse.Namespace) -> int:
    if not PUBLIC_BACKUP.is_file():
        raise FileNotFoundError(f"Backup not found: {PUBLIC_BACKUP}")
    shutil.copy2(PUBLIC_BACKUP, GAMES_JSON)
    print(f"Restored {GAMES_JSON} from {PUBLIC_BACKUP}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import Kaggle game packs and itch.io HTML5 games into data/.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-packs", help="Merge downloaded Practice Pack + Open Jam games into data/.")
    p_sync.add_argument("--include-broken", action="store_true", help="Include bounce_back, pulsegrid, a_dark_room")
    p_sync.set_defaults(func=cmd_sync_packs)

    p_add = sub.add_parser("add-html5", help="Import an itch.io or standalone HTML5 .zip or directory.")
    p_add.add_argument("source", help="Path to HTML5 game .zip archive or extracted folder")
    p_add.add_argument("--id", default=None, help="Game ID slug (default: derived from filename)")
    p_add.add_argument("--title", default=None, help="Display title")
    p_add.add_argument("--genre", default="Itch", help="Genre label (default: Itch)")
    p_add.add_argument("--description", default="HTML5 browser game imported for generalist testing.", help="Game brief description")
    p_add.add_argument(
        "--controls",
        default="Inspect the start screen and controls shown in-game; use keyboard (arrows/WASD/Space/Enter) or mouse as needed.",
        help="Controls text",
    )
    p_add.add_argument("--width", type=int, default=1280, help="Viewport width (default: 1280)")
    p_add.add_argument("--height", type=int, default=720, help="Viewport height (default: 720)")
    p_add.add_argument("--full-viewport", action="store_true", help="Set full_viewport + resize_on_load flags")
    p_add.add_argument("--overwrite", action="store_true", help="Overwrite existing game directory if present")
    p_add.set_defaults(func=cmd_add_html5)

    p_list = sub.add_parser("list", help="List all registered games grouped by split.")
    p_list.set_defaults(func=cmd_list)

    p_reset = sub.add_parser("reset-public", help="Restore data/games.json to the 4 official public games.")
    p_reset.set_defaults(func=cmd_reset_public)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
