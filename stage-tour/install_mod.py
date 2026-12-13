"""Install the local adapter into a user's own Stage Tour installation."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys
import urllib.request
import zipfile
from settings import game_root

ROOT = Path(__file__).resolve().parent
LOADER_URL = "https://builds.bepinex.dev/projects/bepinex_be/793/BepInEx-Unity.IL2CPP-win-x64-6.0.0-be.793%2Bdbc82f0.zip"
LOADER_HASH = "5b63d7d0e92a2448ccd13b738ff95ff1cc1026c6d718555d4df8e6c824953ac4"

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def ensure_closed():
    output = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq StageTour.exe", "/FO", "CSV", "/NH"], creationflags=0x08000000)
    if b"stagetour.exe" in output.lower():
        raise RuntimeError("Close Stage Tour before installing or changing controls.")

def install(game):
    ensure_closed()
    game = Path(game).resolve()
    if not (game / "StageTour.exe").is_file():
        raise ValueError("Select the folder containing StageTour.exe.")
    core = game / "BepInEx/core/BepInEx.Unity.IL2CPP.dll"
    if not core.exists():
        # Never overwrite another loader or a partial installation silently.
        if any((game / name).exists() for name in ("winhttp.dll", "doorstop_config.ini", "BepInEx")):
            raise RuntimeError("An existing/partial loader was found. Install BepInEx IL2CPP build 793 manually, then retry; existing loader files were left intact.")
        with tempfile.TemporaryDirectory(prefix="rb3-loader-") as tmp:
            archive = Path(tmp) / "loader.zip"
            urllib.request.urlretrieve(LOADER_URL, archive)
            if digest(archive) != LOADER_HASH:
                raise RuntimeError("BepInEx download checksum mismatch; nothing was installed.")
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    target = (game / entry.filename).resolve()
                    if not target.is_relative_to(game):
                        raise RuntimeError("Unsafe loader archive path")
                z.extractall(game)
    destination = game / "BepInEx/plugins/RB3Bridge"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("StageTourBridge.dll", "synthetic.wav"):
        source = ROOT / "runtime" / name
        if not source.exists() and name.endswith(".dll"):
            source = ROOT / "runtime/bin/Release/net6.0" / name
        target = destination / name
        if target.exists() and digest(target) != digest(source):
            backup = destination / "backups" / (name + "." + digest(target)[:16])
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                shutil.copy2(target, backup)
        shutil.copy2(source, target)
    launcher=Path(sys.executable).with_name("pythonw.exe")
    if not launcher.exists():launcher=Path(sys.executable)
    (destination/"catalog-launcher.json").write_text(json.dumps({"pythonw":str(launcher),"script":str(ROOT/"music_app.py")},indent=2),encoding="utf-8")
    return destination

def apply_controls(game):
    """Patch only Classic's five lanes and power actions, preserving other bindings."""
    import UnityPy
    ensure_closed()
    expected = {f"FiveLaneGamepad/Lane{i}": ["<Gamepad>/" + control] for i, control in enumerate(
        ("leftTrigger", "leftShoulder", "rightShoulder", "rightTrigger", "buttonSouth"), 1)}
    expected["FiveLaneGamepad/Lane3Alt"] = []
    for mode in ("FiveLaneGamepad", "FourLaneGamepad"):
        expected[mode + "/Power"] = ["<Gamepad>/select", "<DualShockGamepad>/touchpadButton"]
    folder = Path(game) / "StageTour_Data/StreamingAssets/aa/StandaloneWindows64"
    for bundle in sorted(folder.glob("pcgroup*.bundle")):
        # Load bytes so UnityPy cannot keep a Windows file handle open while
        # the verified replacement is atomically installed.
        original = bundle.read_bytes()
        env = UnityPy.load(original)
        for obj in env.objects:
            if obj.type.name != "TextAsset":
                continue
            asset = obj.read()
            if asset.m_Name != "Gamepad.Controller.Shoulders":
                continue
            raw = asset.m_Script if isinstance(asset.m_Script, str) else bytes(asset.m_Script).decode("utf-8")
            data = json.loads(raw.lstrip("\ufeff"))
            bindings = data["Schemes"][0]["Bindings"]
            if all(bindings.get(k) == v for k, v in expected.items()):
                return "Classic controller mapping is already installed."
            before = dict(bindings)
            bindings.update(expected)
            asset.m_Script = ("\ufeff" if raw.startswith("\ufeff") else "") + json.dumps(data, ensure_ascii=False)
            asset.save()
            backup = ROOT / "control-backups" / (bundle.name + "." + hashlib.sha256(original).hexdigest()[:16])
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                backup.write_bytes(original)
            fd, name = tempfile.mkstemp(prefix="rb3-controls-", suffix=".bundle", dir=bundle.parent)
            os.close(fd)
            try:
                Path(name).write_bytes(env.file.save(packer="original"))
                check_env = UnityPy.load(Path(name).read_bytes())
                matches = [o.read() for o in check_env.objects if o.type.name == "TextAsset" and o.read().m_Name == asset.m_Name]
                if len(matches) != 1:
                    raise RuntimeError("Controller asset verification failed")
                check = json.loads(matches[0].m_Script.lstrip("\ufeff"))["Schemes"][0]["Bindings"]
                if check != (before | expected):
                    raise RuntimeError("Controller binding verification failed")
                if bundle.read_bytes() != original:
                    raise RuntimeError("Game changed during patching; retry after the update finishes")
                os.replace(name, bundle)
            finally:
                if Path(name).exists():
                    Path(name).unlink()
            return "Classic controls installed. Touchpad click or Create/Select activates charged power."
    raise RuntimeError("Classic controller bundle not found; this game version may need an updated adapter.")

if __name__ == "__main__":
    import sys
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication([])
    try:
        game = game_root(choose=True)
        if "--controls" in sys.argv:
            message = apply_controls(game)
        else:
            destination = install(game)
            message = f"Mod installed in {destination}.\n\nRun Reapply Guitar Hero Controls for touchpad activation, then export a song and restart Stage Tour. First startup can take several minutes."
        QMessageBox.information(None, "Stage Tour setup", message)
    except Exception as exc:
        QMessageBox.critical(None, "Stage Tour setup failed", str(exc))
        raise SystemExit(1)
