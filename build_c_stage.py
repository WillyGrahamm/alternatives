"""Compile backend modules and packed UI assets into native C .pyd binaries for release builds."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import Cython.Compiler.Main as cython_main

from app.ui_packer import pack_ui

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "build_c"

_CYTHON_DIRECTIVES = {
    "language_level": "3",
    "annotation_typing": False,
    "binding": True,
    "always_allow_keywords": True,
    "emit_code_comments": False,
}


def _find_python_lib(py_root: Path, ver_tag: str) -> tuple[str, str]:
    libs_dir = py_root / "libs"
    if (libs_dir / f"python{ver_tag}.lib").is_file():
        return str(libs_dir), f"python{ver_tag}"
    if (py_root / f"python{ver_tag}.dll").is_file():
        return str(py_root), f"python{ver_tag}"
    raise FileNotFoundError(f"Could not find python{ver_tag} library under {py_root}")


def _gcc_compile(job: tuple[Path, Path, Path, str, str, str]) -> None:
    py_file, c_file, pyd_file, inc_dir, lib_dir, lib_name = job
    cmd = [
        "gcc",
        "-O2",
        "-s",
        "-shared",
        "-DMS_WIN64",
        f"-I{inc_dir}",
        str(c_file),
        f"-L{lib_dir}",
        f"-l{lib_name}",
        "-o",
        str(pyd_file),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"GCC compilation failed for {py_file.name}:\n{res.stderr[-1200:]}")
    py_file.unlink(missing_ok=True)
    c_file.unlink(missing_ok=True)


def build_c_stage() -> Path:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    stage_app = STAGE / "app"
    stage_ui = STAGE / "ui"
    stage_app.mkdir(parents=True, exist_ok=True)
    stage_ui.mkdir(parents=True, exist_ok=True)

    for py_src in sorted((ROOT / "app").glob("*.py")):
        if py_src.name == "_ui_packed.py":
            continue
        shutil.copy2(py_src, stage_app / py_src.name)

    pack_ui(project_root=ROOT, output_path=stage_app / "_ui_packed.py")

    shutil.copy2(ROOT / "run.py", stage_app / "_launcher.py")
    (STAGE / "run.py").write_text(
        "from app._launcher import main\n\nif __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )
    (stage_app / "__init__.py").write_text("# alternatives\n", encoding="utf-8")

    for icon_name in ("alternatives.ico", "alternativesico.svg"):
        src_icon = ROOT / "ui" / icon_name
        if src_icon.is_file():
            shutil.copy2(src_icon, stage_ui / icon_name)

    shutil.copy2(ROOT / "alternatives.spec", STAGE / "alternatives.spec")

    inc_dir = sysconfig.get_path("include")
    if not inc_dir:
        raise RuntimeError("Python include directory not found.")
    py_root = Path(sys.executable).resolve().parent
    ver_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    lib_dir, lib_name = _find_python_lib(py_root, ver_tag)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or f".cp{ver_tag}-win_amd64.pyd"

    targets = sorted(p for p in stage_app.glob("*.py") if p.name != "__init__.py")
    jobs: list[tuple[Path, Path, Path, str, str, str]] = []

    old_cwd = os.getcwd()
    os.chdir(STAGE)
    try:
        for py_file in targets:
            c_file = py_file.with_suffix(".c")
            result = cython_main.compile(
                f"app/{py_file.name}",
                cython_main.CompilationOptions(
                    cplus=False,
                    output_file=str(c_file),
                    compiler_directives=dict(_CYTHON_DIRECTIVES),
                ),
            )
            if getattr(result, "num_errors", 0):
                raise RuntimeError(f"Cython failed on {py_file.name}")
            pyd_file = stage_app / f"{py_file.stem}{ext_suffix}"
            jobs.append((py_file, c_file, pyd_file, inc_dir, lib_dir, lib_name))
    finally:
        os.chdir(old_cwd)

    workers = max(2, min(8, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_gcc_compile, jobs))

    compiled = list(stage_app.glob("*.pyd"))
    if len(compiled) != len(targets):
        raise RuntimeError(f"Expected {len(targets)} compiled .pyd modules, found {len(compiled)}.")
    print(f"Compiled {len(compiled)} modules to native C extensions in {STAGE}")
    return STAGE


if __name__ == "__main__":
    build_c_stage()
