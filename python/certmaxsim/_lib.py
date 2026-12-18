"""Native C++17 libcertmaxsim loader (strictly offline; compiles once if uninstalled editable checkout)."""
from __future__ import annotations
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

_LIB_CACHE: tuple[ctypes.CDLL, dict] | None = None

c_f32_p = ctypes.POINTER(ctypes.c_float)
c_f64_p = ctypes.POINTER(ctypes.c_double)
c_i8_p = ctypes.POINTER(ctypes.c_int8)
c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_i16_p = ctypes.POINTER(ctypes.c_int16)
c_i32_p = ctypes.POINTER(ctypes.c_int32)
c_i64_p = ctypes.POINTER(ctypes.c_int64)


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.certmaxsim_isa_name.argtypes = []
    lib.certmaxsim_isa_name.restype = ctypes.c_char_p

    lib.certmaxsim_pack_docs_i8.argtypes = [
        c_f32_p, c_i64_p, ctypes.c_int32, ctypes.c_int32,
        c_i8_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.certmaxsim_pack_docs_i8.restype = None

    lib.certmaxsim_int16xint8_screen.argtypes = [
        c_i16_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32,
        c_i8_p, c_f32_p, c_f32_p, c_f32_p, c_i64_p, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float,
        c_f32_p, c_f32_p, c_f32_p, c_u8_p,
    ]
    lib.certmaxsim_int16xint8_screen.restype = None

    lib.certmaxsim_int8xint8_screen.argtypes = [
        c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32,
        c_i8_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p, c_i64_p, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float,
        c_f32_p, c_f32_p, c_f32_p, c_u8_p,
    ]
    lib.certmaxsim_int8xint8_screen.restype = None

    lib.certmaxsim_exact_fp32_subset.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_i64_p, c_i64_p, ctypes.c_int32, c_f32_p,
    ]
    lib.certmaxsim_exact_fp32_subset.restype = None

    lib.certmaxsim_exact_fp64_subset.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_i64_p, c_i64_p, ctypes.c_int32, c_f64_p,
    ]
    lib.certmaxsim_exact_fp64_subset.restype = None


def load_lib() -> tuple[ctypes.CDLL, dict]:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    pkg_dir = Path(__file__).resolve().parent
    so_path = pkg_dir / f"libcertmaxsim{ext}"
    built_from_source = False

    if not so_path.is_file():
        # Editable / source-tree fallback: compile once into a private temp dir
        repo_root = pkg_dir.parent.parent
        src = repo_root / "cpp" / "src" / "int8_exact_leader.cpp"
        inc = repo_root / "cpp" / "include"
        if not src.is_file():
            raise FileNotFoundError(f"Missing native library {so_path} and source {src}")
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError("No C++17 compiler found (g++ or clang++ required).")
        mach = platform.machine().lower()
        flags = ["-O3", "-std=c++17", "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC", "-I", str(inc)]
        if mach in ("x86_64", "amd64"):
            cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore") if Path("/proc/cpuinfo").is_file() else ""
            if "avx2" in cpuinfo.lower():
                flags.append("-mavx2")
        elif mach in ("aarch64", "arm64"):
            flags.append("-march=armv8.2-a+dotprod")
        tmp = Path(tempfile.mkdtemp(prefix="certmaxsim-so-"))
        so_path = tmp / f"libcertmaxsim{ext}"
        subprocess.run([cxx, *flags, str(src), "-o", str(so_path)], check=True)
        built_from_source = True

    lib = ctypes.CDLL(str(so_path))
    _configure_signatures(lib)
    meta = {
        "so_path": str(so_path),
        "so_sha256": hashlib.sha256(so_path.read_bytes()).hexdigest(),
        "isa": lib.certmaxsim_isa_name().decode("ascii"),
        "machine": platform.machine(),
        "built_from_source": built_from_source,
    }
    _LIB_CACHE = (lib, meta)
    return _LIB_CACHE
