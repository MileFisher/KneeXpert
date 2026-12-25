#!/usr/bin/env python3
"""Interactive CLI setup wizard for KneeXpert (macOS, Windows, Linux)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path.home() / ".kneexpert"
APP_PATH_FILE = CONFIG_DIR / "app_path"

COPY_IGNORES = (
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".DS_Store",
    "*.pid",
    "*.log",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite",
    "*.sqlite3",
)

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def style(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(text: str) -> str:
    return style(text, "1")


def cyan(text: str) -> str:
    return style(text, "36")


def green(text: str) -> str:
    return style(text, "32")


def yellow(text: str) -> str:
    return style(text, "33")


def dim(text: str) -> str:
    return style(text, "2")


def red(text: str) -> str:
    return style(text, "31")


def default_install_dir(system_name: str | None = None) -> Path:
    os_name = system_name or platform.system()
    if os_name == "Darwin":
        return Path.home() / "Applications" / "KneeXpert"
    if os_name == "Windows":
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
        return base / "KneeXpert"
    return Path.home() / ".local" / "share" / "KneeXpert"


def print_banner() -> None:
    line = "=" * 58
    print()
    print(cyan(line))
    print(bold("   KneeXpert Interactive Setup"))
    print(dim("   Offline-capable Desktop & Local Clinical AI Workspace"))
    print(cyan(line))
    print()


def print_step(num: int, total: int, title: str) -> None:
    print(bold(f"[{num}/{total}] {title}"))
    print(dim("-" * 58))


def ask_choice(prompt: str, options: list[tuple[str, str]], default: int = 1) -> str:
    for idx, (_, label) in enumerate(options, start=1):
        suffix = dim("  [default]") if idx == default else ""
        print(f"   {cyan(f'[{idx}]')} {label}{suffix}")
    while True:
        try:
            raw = input(f"   {prompt} [1-{len(options)}, default {default}]: ").strip()
        except EOFError:
            raw = ""
        if not raw:
            return options[default - 1][0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        print(yellow(f"   Please enter a number between 1 and {len(options)}."))


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        try:
            raw = input(f"   {prompt} [{hint}]: ").strip().lower()
        except EOFError:
            return default
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print(yellow("   Please enter y or n."))


def resolve_install_dir(chosen: Path) -> Path:
    """Ensure installations always live inside a KneeXpert/ folder at the target directory."""
    resolved = chosen.expanduser().resolve()
    if resolved.name.lower() == "kneexpert":
        return resolved
    return resolved / "KneeXpert"


def ask_path(prompt: str, default_path: Path) -> Path:
    while True:
        try:
            raw = input(f"   {prompt} [{default_path}]: ").strip()
        except EOFError:
            raw = ""
        chosen = Path(raw).expanduser() if raw else default_path
        try:
            resolved = chosen.resolve()
        except OSError:
            resolved = chosen.absolute()
        if resolved.exists() and not resolved.is_dir():
            print(red(f"   Path exists and is a file: {resolved}"))
            continue
        return resolve_install_dir(resolved)


def is_valid_kneexpert_root(path: Path) -> bool:
    return (path / "backend" / "app.py").is_file()


def save_app_location(app_dir: Path, config_file: Path = APP_PATH_FILE) -> Path:
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(f"{app_dir.resolve()}\n", encoding="utf-8")
    return config_file


def install_to_directory(src: Path, dst: Path) -> Path:
    src_res = src.resolve()
    dst_res = dst.resolve()
    if src_res == dst_res:
        return dst_res
    if dst_res.is_relative_to(src_res):
        raise ValueError(f"Target directory cannot be inside source directory: {dst_res}")
    dst_res.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_res,
        dst_res,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*COPY_IGNORES),
    )
    return dst_res


def write_backend_env(app_dir: Path, model_source: str) -> Path:
    env_path = app_dir / "backend" / ".env"
    example_path = app_dir / "backend" / ".env.example"
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    elif example_path.is_file():
        lines = example_path.read_text(encoding="utf-8").splitlines()
    else:
        lines = []

    updated = False
    out_lines: list[str] = []
    for line in lines:
        if line.strip().startswith("MODEL_SOURCE="):
            out_lines.append(f"MODEL_SOURCE={model_source}")
            updated = True
        else:
            out_lines.append(line)
    if not updated:
        out_lines.append(f"MODEL_SOURCE={model_source}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return env_path


def install_shortcut(
    app_dir: Path,
    target: str,
    system_name: str | None = None,
    home_dir: Path | None = None,
) -> Path | None:
    if target == "none":
        return None
    os_name = system_name or platform.system()
    home = home_dir or Path.home()

    if os_name == "Darwin":
        src_app = app_dir / "application" / "macos" / "KneeXpert.app"
        if not src_app.exists():
            return None
        dest_parent = (
            Path("/Applications")
            if target == "system_apps"
            else home / "Applications"
            if target == "user_apps"
            else home / "Desktop"
        )
        dest_parent.mkdir(parents=True, exist_ok=True)
        dest_app = dest_parent / "KneeXpert.app"
        if dest_app.resolve() == src_app.resolve():
            return dest_app
        if dest_app.exists() or dest_app.is_symlink():
            if dest_app.is_symlink():
                dest_app.unlink()
            else:
                shutil.rmtree(dest_app)
        shutil.copytree(src_app, dest_app)
        # Clear macOS quarantine flag on copied bundle if present.
        if shutil.which("xattr"):
            subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(dest_app)], check=False, stderr=subprocess.DEVNULL)
        return dest_app

    if os_name == "Linux":
        launcher = app_dir / "application" / "linux" / "KneeXpert.sh"
        dest_parent = (
            home / ".local" / "share" / "applications"
            if target == "linux_menu"
            else home / "Desktop"
        )
        dest_parent.mkdir(parents=True, exist_ok=True)
        desktop_file = dest_parent / "KneeXpert.desktop"
        desktop_file.write_text(
            "\n".join(
                [
                    "[Desktop Entry]",
                    "Version=1.0",
                    "Type=Application",
                    "Name=KneeXpert",
                    "Comment=Knee Osteoarthritis Clinical Diagnostics Desktop App",
                    f'Exec="{launcher}"',
                    "Icon=applications-science",
                    "Terminal=true",
                    "Categories=Science;MedicalSoftware;",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        desktop_file.chmod(0o755)
        return desktop_file

    if os_name == "Windows":
        launcher = app_dir / "application" / "windows" / "KneeXpert.bat"
        if target == "desktop":
            dest_parent = home / "Desktop"
        else:
            appdata = os.environ.get("APPDATA")
            base = Path(appdata) if appdata else home / "AppData" / "Roaming"
            dest_parent = base / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        dest_parent.mkdir(parents=True, exist_ok=True)
        lnk_path = dest_parent / "KneeXpert.lnk"
        ps_cmd = (
            "$s=(New-Object -COM WScript.Shell).CreateShortcut("
            f"'{lnk_path}');"
            f"$s.TargetPath='{launcher}';"
            f"$s.WorkingDirectory='{app_dir}';"
            "$s.Save()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
        return lnk_path

    return None


def setup_python_venv(app_dir: Path) -> Path:
    backend_dir = app_dir / "backend"
    venv_dir = backend_dir / ".venv"
    venv_py = venv_dir / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
    if not venv_py.exists():
        print(dim(f"   Creating virtual environment at {venv_dir}..."))
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    req_file = backend_dir / "requirements.txt"
    uv_bin = shutil.which("uv")
    if uv_bin:
        print(dim("   Installing backend packages with uv..."))
        subprocess.run([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req_file)], check=True)
    else:
        print(dim("   Installing backend packages with pip..."))
        subprocess.run([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run(
            [str(venv_py), "-m", "pip", "install", "--default-timeout=120", "--retries", "10", "-r", str(req_file)],
            check=True,
        )
    return venv_py


def launch_app(app_dir: Path) -> None:
    os_name = platform.system()
    if os_name == "Darwin":
        launcher = app_dir / "application" / "macos" / "KneeXpert.app" / "Contents" / "MacOS" / "KneeXpert"
        subprocess.run([str(launcher)], check=False)
    elif os_name == "Windows":
        launcher = app_dir / "application" / "windows" / "KneeXpert.bat"
        subprocess.run(["cmd", "/c", str(launcher)], check=False)
    else:
        launcher = app_dir / "application" / "linux" / "KneeXpert.sh"
        subprocess.run([str(launcher)], check=False)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive CLI setup wizard for KneeXpert.")
    parser.add_argument("--dir", dest="install_dir", help="Target directory for KneeXpert installation.")
    parser.add_argument(
        "--model-source",
        choices=("huggingface", "local", "auto"),
        help="Default X-ray & MRI model source.",
    )
    parser.add_argument(
        "--shortcut",
        choices=("none", "user_apps", "system_apps", "desktop", "linux_menu", "start_menu"),
        help="Optional OS launcher shortcut target.",
    )
    parser.add_argument("--skip-venv", action="store_true", help="Skip creating backend/.venv during setup.")
    parser.add_argument("--no-launch", action="store_true", help="Do not prompt to launch KneeXpert after setup.")
    parser.add_argument("-y", "--yes", action="store_true", help="Accept defaults without interactive prompts.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    os_name = platform.system()
    recommended_dir = default_install_dir(os_name)

    if not is_valid_kneexpert_root(SOURCE_ROOT):
        print(red(f"Error: backend/app.py not found under {SOURCE_ROOT}. Run from inside the KneeXpert folder."), file=sys.stderr)
        return 1

    print_banner()

    # Environment summary
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    has_dist = (SOURCE_ROOT / "frontend" / "dist" / "index.html").is_file()
    has_ollama = shutil.which("ollama") is not None
    print(f"   OS              : {bold(os_name)}")
    print(f"   Python          : {bold(py_ver)} ({'OK' if sys.version_info >= (3, 11) else yellow('3.11+ recommended')})")
    print(f"   Prebuilt UI     : {green('Ready') if has_dist else yellow('Not built (npm required)')}")
    print(f"   Local Meditron  : {green('Ollama detected') if has_ollama else dim('Not installed (can install inside app)')}")
    print()

    # Step 1: App location
    print_step(1, 4, "Choose KneeXpert App Location")
    print(dim(f"   Current folder: {SOURCE_ROOT}"))
    if args.install_dir:
        target_dir = resolve_install_dir(Path(args.install_dir))
    elif args.yes:
        target_dir = SOURCE_ROOT
    else:
        loc_choice = ask_choice(
            "Where should KneeXpert be set up?",
            [
                ("current", f"Use current folder ({SOURCE_ROOT})"),
                ("recommended", f"Install into {recommended_dir}"),
                ("custom", "Choose a parent folder (creates a KneeXpert/ folder inside)"),
            ],
            default=1,
        )
        if loc_choice == "current":
            target_dir = SOURCE_ROOT
        elif loc_choice == "recommended":
            target_dir = recommended_dir
        else:
            target_dir = ask_path(
                "Enter parent folder (KneeXpert/ will be placed inside)",
                recommended_dir.parent,
            )
    print()

    # Step 2: Desktop shortcut / Applications launcher
    print_step(2, 4, "Desktop App Launcher Shortcut")
    if args.shortcut:
        shortcut_choice = args.shortcut
    elif args.yes:
        shortcut_choice = "none"
    elif os_name == "Darwin":
        shortcut_choice = ask_choice(
            "Install KneeXpert.app shortcut?",
            [
                ("user_apps", f"Install to ~/Applications/KneeXpert.app (recommended)"),
                ("system_apps", "Install to /Applications/KneeXpert.app"),
                ("desktop", "Place on ~/Desktop/KneeXpert.app"),
                ("none", "Skip (launch from application/macos/KneeXpert.app)"),
            ],
            default=1,
        )
    elif os_name == "Windows":
        shortcut_choice = ask_choice(
            "Create a Windows shortcut?",
            [
                ("desktop", "Create Desktop shortcut (KneeXpert.lnk)"),
                ("start_menu", "Add to Start Menu Programs"),
                ("none", "Skip (launch from application\\windows\\KneeXpert.bat)"),
            ],
            default=1,
        )
    else:
        shortcut_choice = ask_choice(
            "Create a Linux desktop entry?",
            [
                ("linux_menu", "Install to Application Menu (~/.local/share/applications)"),
                ("desktop", "Place KneeXpert.desktop on ~/Desktop"),
                ("none", "Skip (launch from application/linux/KneeXpert.sh)"),
            ],
            default=1,
        )
    print()

    # Step 3: Model source
    print_step(3, 4, "X-Ray & MRI Model Source")
    if args.model_source:
        model_source = args.model_source
    elif args.yes:
        model_source = "huggingface"
    else:
        model_source = ask_choice(
            "Select default model source:",
            [
                ("huggingface", "Hugging Face on-demand (fast setup, ~200 MB cached on first run)"),
                ("local", "Local models only (offline — download selected checkpoints in Settings)"),
                ("auto", "Auto (use local checkpoints if installed, otherwise Hugging Face)"),
            ],
            default=1,
        )
    print()

    # Step 4: Python environment
    print_step(4, 4, "Local Python Environment (No Docker Required)")
    if args.skip_venv:
        run_venv = False
    elif args.yes:
        run_venv = False
    else:
        run_venv = ask_yes_no("Set up backend Python environment now? (recommended)", default=True)
    print()

    # Summary & confirmation
    print(cyan("-" * 58))
    print(bold("   Setup Summary"))
    print(f"   App Location   : {target_dir}")
    print(f"   Config Pointer : {APP_PATH_FILE}")
    print(f"   Shortcut       : {shortcut_choice}")
    print(f"   Model Source   : {model_source}")
    print(f"   Python .venv   : {'Install now' if run_venv else 'Defer to first launch'}")
    print(cyan("-" * 58))
    print()

    if not args.yes and not ask_yes_no("Proceed with setup?", default=True):
        print(yellow("Setup cancelled."))
        return 0

    try:
        if target_dir.resolve() != SOURCE_ROOT.resolve():
            print(f"Copying KneeXpert to {target_dir}...")
            install_to_directory(SOURCE_ROOT, target_dir)
            print(green(f"✓ Copied files to {target_dir}"))

        save_app_location(target_dir)
        print(green(f"✓ Saved app location to {APP_PATH_FILE}"))

        env_path = write_backend_env(target_dir, model_source)
        print(green(f"✓ Configured {env_path} (MODEL_SOURCE={model_source})"))

        if shortcut_choice != "none":
            try:
                shortcut_path = install_shortcut(target_dir, shortcut_choice, os_name)
                if shortcut_path:
                    print(green(f"✓ Installed launcher shortcut: {shortcut_path}"))
            except PermissionError as exc:
                print(yellow(f"! Could not write shortcut ({exc}). Launch directly from {target_dir / 'application'}"))

        if run_venv:
            setup_python_venv(target_dir)
            print(green(f"✓ Local Python environment ready at {target_dir / 'backend' / '.venv'}"))
    except Exception as exc:
        print(red(f"Setup failed: {exc}"), file=sys.stderr)
        return 1

    print()
    print(green(bold("KneeXpert setup complete!")))
    if os_name == "Darwin":
        print(f"   Open: {target_dir / 'application' / 'macos' / 'KneeXpert.app'}")
    elif os_name == "Windows":
        print(f"   Open: {target_dir / 'application' / 'windows' / 'KneeXpert.bat'}")
    else:
        print(f"   Open: {target_dir / 'application' / 'linux' / 'KneeXpert.sh'}")
    print()

    if not args.no_launch and not args.yes:
        if ask_yes_no("Launch KneeXpert Desktop now?", default=True):
            launch_app(target_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
