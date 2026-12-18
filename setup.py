"""Build pure C++17 libcertmaxsim.so during pip install (zero Python.h required)."""
from __future__ import annotations
import os
import platform
import shutil
import subprocess
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


def compile_shared_lib(dst_so: Path) -> None:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++17 compiler found (g++ or clang++ required).")
    mach = platform.machine().lower()
    flags = [
        "-O3", "-std=c++17", "-ffp-contract=off", "-fno-fast-math",
        "-shared", "-fPIC",
        "-I", str(ROOT / "cpp" / "include"),
    ]
    if mach in ("x86_64", "amd64"):
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore") if Path("/proc/cpuinfo").is_file() else ""
        if "avx2" in cpuinfo.lower():
            flags.append("-mavx2")
    elif mach in ("aarch64", "arm64"):
        flags.append("-march=armv8.2-a+dotprod")
    dst_so.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cxx, *flags, str(ROOT / "cpp" / "src" / "int8_exact_leader.cpp"), "-o", str(dst_so)]
    subprocess.run(cmd, check=True)


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        out_so = Path(self.build_lib) / "certmaxsim" / f"libcertmaxsim{ext}"
        compile_shared_lib(out_so)


if __name__ == "__main__":
    setup(cmdclass={"build_py": build_py})
