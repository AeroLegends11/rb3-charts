"""Machine-local paths, never hard-coded into the shared package."""
from pathlib import Path
import json
import os
import re

CONFIG = Path(__file__).with_name("local-settings.json")

def settings():
    return json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}

def rb3_root():
    bundled = Path(__file__).resolve().parent.parent
    root = Path(os.environ.get("RB3_CHARTS_ROOT") or settings().get("rb3_root") or bundled)
    if not (root / "rb3charts/gui.py").is_file():
        raise ValueError("RB3 Charts folder not found. Use the supplied launcher or configure rb3_root in local-settings.json.")
    return root

def game_root(choose=False):
    value = os.environ.get("STAGE_TOUR_ROOT") or settings().get("game_root")
    if value and (Path(value) / "StageTour.exe").is_file():
        return Path(value)
    roots = []
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                roots.append(Path(winreg.QueryValueEx(key, "SteamPath")[0]))
        except OSError:
            pass
    libraries = list(roots)
    for root in roots:
        manifest = root / "steamapps/libraryfolders.vdf"
        if manifest.exists():
            libraries.extend(Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', manifest.read_text(encoding="utf-8")))
    candidates = list(dict.fromkeys(p / "steamapps/common/STAGE TOUR" for p in libraries if (p / "steamapps/common/STAGE TOUR/StageTour.exe").is_file()))
    if len(candidates) == 1:
        return candidates[0]
    if choose:
        from PySide6.QtWidgets import QFileDialog
        picked = QFileDialog.getExistingDirectory(None, "Select STAGE TOUR folder containing StageTour.exe")
        if picked and (Path(picked) / "StageTour.exe").is_file():
            data = settings()
            data["game_root"] = picked
            CONFIG.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return Path(picked)
    raise ValueError("Stage Tour was not found. Run Install Stage Tour Mod or set STAGE_TOUR_ROOT.")
