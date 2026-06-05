#!/usr/bin/env python3
"""
Automatic installer for seg_tracking.

Run:
    python3 setup.py

No arguments needed.

Targets:
    - NVIDIA Jetson / JetPack / L4T
    - Raspberry Pi
    - Ubuntu/Debian x86_64
    - Generic Linux ARM/aarch64

Main Jetson behavior:
    - Detects Jetson from /etc/nv_tegra_release and device-tree.
    - For JetPack 6.x / L4T R36.x, installs the Jetson AI Lab CUDA 12.6 PyTorch stack:
          torch==2.8.0
          torchvision==0.23.0
          torchaudio==2.8.0
      from:
          https://pypi.jetson-ai-lab.io/jp6/cu126
          https://pypi.jetson-ai-lab.dev/jp6/cu126
    - Pins NumPy to 1.26.4 on Jetson, not NumPy 2.x.
    - Installs cuSPARSELt before Jetson PyTorch.
    - Installs nvidia-cudss-cu12 as a safety dependency for newer PyTorch wheels.
    - Verifies a real CUDA cuDNN Conv2d before declaring success.

Important:
    This is an installer script, not a setuptools packaging file.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import site
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


# =============================================================================
# Version pins
# =============================================================================

JETSON_NUMPY = "numpy==1.26.4"

JETSON_TORCH_PACKAGES = [
    "torch==2.8.0",
    "torchvision==0.23.0",
    "torchaudio==2.8.0",
]

JETSON_TORCH_INDEXES = [
    "https://pypi.jetson-ai-lab.io/jp6/cu126",
    "https://pypi.jetson-ai-lab.dev/jp6/cu126",
]

GENERIC_NUMPY = "numpy>=1.26.4,<3"

GENERIC_TORCH_PACKAGES = [
    "torch",
    "torchvision",
    "torchaudio",
]

# Do not let ultralytics auto-upgrade torch/numpy/opencv on Jetson.
COMMON_PACKAGES_BEFORE_ULTRALYTICS = [
    "Pillow>=10.4.0",
    "PyYAML>=6.0.1",
    "SpeechRecognition>=3.10.0",
    "timm>=1.0.0",
    "transformers>=4.40.0",
    "pynput>=1.7.6",
    "scikit-fuzzy>=0.5.0",
    "requests>=2.31.0",
    "tqdm>=4.66.0",
    "matplotlib>=3.7.0",
    "pandas>=2.0.0",
    "scipy>=1.10.0",
    "psutil>=5.9.0",
    "py-cpuinfo>=9.0.0",
    "seaborn>=0.12.0",
]

# Ultralytics dependency set, installed manually so we can prevent it from
# replacing Jetson torch/numpy with bad versions.
ULTRALYTICS_PACKAGE = "ultralytics>=8.3.0"

# Normal OpenCV pip wheel. On Jetson this is still usually fine for cv2 import.
# If you need GStreamer camera pipelines, system OpenCV may be better, but venvs
# do not usually see apt's python3-opencv unless created with --system-site-packages.
OPENCV_PACKAGE = "opencv-python>=4.8.0"

APT_PACKAGES_COMMON = [
    "python3-pip",
    "python3-dev",
    "build-essential",
    "pkg-config",
    "libjpeg-dev",
    "zlib1g-dev",
    "libopenblas-dev",
    "libportaudio2",
    "portaudio19-dev",
    "v4l-utils",
    "ffmpeg",
    "fonts-dejavu-core",
    "fontconfig",
]

APT_PACKAGES_JETSON = [
    "python3-pip",
    "python3-dev",
    "build-essential",
    "pkg-config",
    "libjpeg-dev",
    "zlib1g-dev",
    "libopenblas-dev",
    "libopenmpi-dev",
    "libomp-dev",
    "libportaudio2",
    "portaudio19-dev",
    "v4l-utils",
    "ffmpeg",
    "fonts-dejavu-core",
    "fontconfig",
    "nvidia-jetpack",
]

APT_PACKAGES_RPI = [
    "python3-pip",
    "python3-dev",
    "build-essential",
    "pkg-config",
    "libjpeg-dev",
    "zlib1g-dev",
    "libopenblas-dev",
    "libportaudio2",
    "portaudio19-dev",
    "v4l-utils",
    "ffmpeg",
    "fonts-dejavu-core",
    "fontconfig",
]

BROKEN_OR_CONFLICTING_PIP_PACKAGES = [
    "torch",
    "torchvision",
    "torchaudio",
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
    "numpy",
]


# =============================================================================
# Command helpers
# =============================================================================

def run(
    cmd: list[str],
    *,
    check: bool = True,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess:
    print()
    print("+", " ".join(str(x) for x in cmd))
    return subprocess.run(
        cmd,
        check=check,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
    )


def run_capture(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
    )


def pip_cmd() -> list[str]:
    return [sys.executable, "-m", "pip"]


def pip_install(packages: list[str], *, check: bool = True, extra: list[str] | None = None) -> bool:
    if not packages:
        return True

    cmd = pip_cmd() + ["install"]
    if extra:
        cmd += extra
    cmd += packages

    result = run(cmd, check=check)
    return result.returncode == 0


def pip_uninstall(packages: list[str]) -> None:
    if packages:
        run(pip_cmd() + ["uninstall", "-y", *packages], check=False)


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(errors="ignore").strip("\x00\n ")
    except Exception:
        return ""


def is_debian_like() -> bool:
    text = read_text("/etc/os-release").lower()
    return any(x in text for x in ["ubuntu", "debian", "raspbian"])


# =============================================================================
# Platform detection
# =============================================================================

def detect_jetson() -> dict[str, str | bool]:
    nv_tegra = read_text("/etc/nv_tegra_release")
    model = read_text("/proc/device-tree/model")
    compatible = read_text("/proc/device-tree/compatible").replace("\x00", "\n")

    lower = f"{nv_tegra}\n{model}\n{compatible}".lower()

    is_jetson = (
        bool(nv_tegra)
        or "jetson" in lower
        or "nvidia,tegra" in lower
        or "nvidia,p3767" in lower
        or "nvidia,p3768" in lower
        or "nvidia,p3701" in lower
        or "nvidia,p3702" in lower
        or "nvidia,p3509" in lower
    )

    l4t_major = ""
    l4t_revision = ""

    match = re.search(r"R(\d+).*REVISION:\s*([0-9.]+)", nv_tegra)
    if match:
        l4t_major = match.group(1)
        l4t_revision = match.group(2)

    return {
        "is_jetson": is_jetson,
        "model": model,
        "compatible": compatible,
        "nv_tegra_release": nv_tegra,
        "l4t_major": l4t_major,
        "l4t_revision": l4t_revision,
    }


def detect_pi() -> dict[str, str | bool]:
    model = read_text("/proc/device-tree/model")
    cpuinfo = read_text("/proc/cpuinfo")
    lower = f"{model}\n{cpuinfo}".lower()

    return {
        "is_pi": "raspberry pi" in lower,
        "model": model,
    }


def detect_platform() -> dict:
    return {
        "system": platform.system(),
        "machine": platform.machine().lower(),
        "python": sys.version.split()[0],
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "debian_like": is_debian_like(),
        "jetson": detect_jetson(),
        "pi": detect_pi(),
        "venv": os.environ.get("VIRTUAL_ENV", ""),
    }


def print_platform(info: dict) -> None:
    print("=" * 80)
    print("Detected system")
    print("=" * 80)
    print(f"System : {info['system']}")
    print(f"Arch   : {info['machine']}")
    print(f"Python : {info['python']}")
    print(f"Venv   : {info['venv'] or '(not detected)'}")

    if info["jetson"]["is_jetson"]:
        print("Device : NVIDIA Jetson")
        print(f"Model  : {info['jetson']['model']}")
        print(f"L4T    : R{info['jetson']['l4t_major']} revision {info['jetson']['l4t_revision']}")
        print(f"nv_tegra_release: {info['jetson']['nv_tegra_release']}")
    elif info["pi"]["is_pi"]:
        print("Device : Raspberry Pi")
        print(f"Model  : {info['pi']['model']}")
    else:
        print("Device : Generic Linux")


def require_supported_python_for_jetson(info: dict) -> None:
    if not info["jetson"]["is_jetson"]:
        return

    if info["python_major_minor"] != "3.10":
        raise SystemExit(
            "\nERROR: JetPack 6 / L4T R36 PyTorch wheels are expected for Python 3.10.\n"
            f"You are using Python {info['python']}.\n"
            "Create a Python 3.10 venv and rerun setup.py.\n"
        )


# =============================================================================
# APT
# =============================================================================

def apt_install_if_available(info: dict) -> None:
    if not info["debian_like"]:
        print()
        print("Skipping apt packages: not Debian/Ubuntu/Raspberry Pi OS.")
        return

    if not command_exists("apt"):
        print()
        print("Skipping apt packages: apt not found.")
        return

    sudo: list[str] = []
    if os.geteuid() != 0:
        if command_exists("sudo"):
            sudo = ["sudo"]
        else:
            print()
            print("Skipping apt packages: sudo not found and not running as root.")
            return

    if info["jetson"]["is_jetson"]:
        packages = APT_PACKAGES_JETSON
    elif info["pi"]["is_pi"]:
        packages = APT_PACKAGES_RPI
    else:
        packages = APT_PACKAGES_COMMON

    run(sudo + ["apt", "update"], check=False)
    run(sudo + ["apt", "install", "-y", *packages], check=False)


# =============================================================================
# CUDA / Jetson helpers
# =============================================================================

def get_site_package_dirs() -> list[Path]:
    paths: list[Path] = []

    try:
        for p in site.getsitepackages():
            path = Path(p)
            if path.exists() and path not in paths:
                paths.append(path)
    except Exception:
        pass

    try:
        p = site.getusersitepackages()
        path = Path(p)
        if path.exists() and path not in paths:
            paths.append(path)
    except Exception:
        pass

    return paths


def find_library_dirs(patterns: list[str]) -> list[Path]:
    dirs: list[Path] = []

    search_roots = [
        Path("/usr/local/cuda/lib64"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/local/lib"),
    ]

    search_roots += get_site_package_dirs()

    for root in search_roots:
        if not root.exists():
            continue

        for pattern in patterns:
            for match in root.rglob(pattern):
                parent = match.parent
                if parent not in dirs:
                    dirs.append(parent)

    return dirs


def prepend_ld_library_path(paths: list[Path]) -> None:
    if not paths:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    new_parts = [str(p) for p in paths]
    if current:
        new_parts.append(current)

    os.environ["LD_LIBRARY_PATH"] = ":".join(new_parts)


def patch_venv_activate_library_paths(paths: list[Path]) -> None:
    venv = os.environ.get("VIRTUAL_ENV")
    if not venv or not paths:
        return

    activate = Path(venv) / "bin" / "activate"
    if not activate.exists():
        return

    marker_begin = "# >>> seg_tracking CUDA extra LD_LIBRARY_PATH >>>"
    marker_end = "# <<< seg_tracking CUDA extra LD_LIBRARY_PATH <<<"

    lines = [marker_begin]
    for path in paths:
        lines.append(f'export LD_LIBRARY_PATH="{path}:$LD_LIBRARY_PATH"')
    lines.append(marker_end)
    block = "\n".join(lines) + "\n"

    text = activate.read_text(errors="ignore")

    if marker_begin in text and marker_end in text:
        text = re.sub(
            re.escape(marker_begin) + r".*?" + re.escape(marker_end) + r"\n?",
            block,
            text,
            flags=re.DOTALL,
        )
    else:
        text = text.rstrip() + "\n\n" + block

    activate.write_text(text)

    print()
    print("Patched venv activation file with CUDA runtime library paths:")
    print(f"  {activate}")
    for path in paths:
        print(f"  {path}")


def install_cusparselt_for_jetson() -> None:
    """
    NVIDIA documents cuSPARSELt as required before PyTorch 24.06+ installs.

    This runs PyTorch's official helper script with CUDA_VERSION=12.6.
    """
    if Path("/usr/local/cuda/lib64/libcusparseLt.so").exists():
        print()
        print("cuSPARSELt already present: /usr/local/cuda/lib64/libcusparseLt.so")
        return

    print()
    print("Installing cuSPARSELt for CUDA 12.6")

    with tempfile.TemporaryDirectory(prefix="seg_tracking_cusparselt_") as td:
        td_path = Path(td)
        script = td_path / "install_cusparselt.sh"

        run(
            [
                "wget",
                "-O",
                str(script),
                "https://raw.githubusercontent.com/pytorch/pytorch/5c6af2b583709f6176898c017424dc9981023c28/.ci/docker/common/install_cusparselt.sh",
            ],
            check=True,
        )

        script.chmod(0o755)

        env = os.environ.copy()
        env["CUDA_VERSION"] = "12.6"

        sudo: list[str] = []
        if os.geteuid() != 0 and command_exists("sudo"):
            sudo = ["sudo", "-E"]

        run(sudo + ["bash", str(script)], check=False, env=env)


def install_cudss_runtime() -> None:
    """
    Some Jetson PyTorch builds use libcudss.so.0. Installing this pip runtime is
    harmless if the wheel does not need it, and fixes imports if it does.
    """
    print()
    print("Installing nvidia-cudss-cu12 runtime")
    pip_install(["nvidia-cudss-cu12"], check=False)


def refresh_cuda_runtime_paths() -> None:
    dirs = find_library_dirs(
        [
            "libcudss.so*",
            "libcusparseLt.so*",
        ]
    )

    if not dirs:
        return

    prepend_ld_library_path(dirs)
    patch_venv_activate_library_paths(dirs)


def check_system_cudnn() -> None:
    libs = sorted(glob.glob("/usr/lib/aarch64-linux-gnu/libcudnn*.so*"))
    print()
    print("System cuDNN libraries:")
    if not libs:
        print("  No /usr/lib/aarch64-linux-gnu/libcudnn*.so* files found.")
        return

    for lib in libs:
        print(f"  {lib}")


# =============================================================================
# Install flows
# =============================================================================

def upgrade_pip() -> None:
    pip_install(["--upgrade", "pip", "setuptools", "wheel"], check=False)


def clean_conflicting_python_packages() -> None:
    print()
    print("Removing conflicting Python packages")
    pip_uninstall(BROKEN_OR_CONFLICTING_PIP_PACKAGES)


def install_torch_for_jetson(info: dict) -> bool:
    l4t_major = str(info["jetson"]["l4t_major"])

    if l4t_major != "36":
        print()
        print("Jetson detected, but automatic torch install is only configured for L4T R36.x / JetPack 6.x.")
        return False

    require_supported_python_for_jetson(info)

    check_system_cudnn()
    install_cusparselt_for_jetson()
    install_cudss_runtime()
    refresh_cuda_runtime_paths()

    print()
    print("Installing Jetson NumPy pin")
    pip_install([JETSON_NUMPY], check=True)

    for index_url in JETSON_TORCH_INDEXES:
        print()
        print("=" * 80)
        print(f"Trying Jetson PyTorch stack from: {index_url}")
        print("=" * 80)

        result = run(
            pip_cmd()
            + [
                "install",
                "--no-cache-dir",
                "--force-reinstall",
                "--index-url",
                index_url,
                *JETSON_TORCH_PACKAGES,
            ],
            check=False,
            env=os.environ.copy(),
        )

        if result.returncode != 0:
            print()
            print(f"PyTorch install failed from {index_url}")
            continue

        install_cudss_runtime()
        refresh_cuda_runtime_paths()

        if verify_torch_cuda_conv(strict=False):
            return True

        print()
        print(f"Installed from {index_url}, but CUDA Conv2d verification failed.")
        print("Trying the next Jetson index if available.")

        pip_uninstall(["torch", "torchvision", "torchaudio"])

    return False


def install_torch_generic() -> bool:
    print()
    print("Installing generic PyPI torch stack")
    pip_install([GENERIC_NUMPY], check=True)

    result = run(
        pip_cmd() + ["install", "--no-cache-dir", *GENERIC_TORCH_PACKAGES],
        check=False,
    )

    return result.returncode == 0


def install_common_python_packages(*, is_jetson: bool) -> None:
    print()
    print("Installing common Python packages")

    if is_jetson:
        pip_install([JETSON_NUMPY], check=True)
    else:
        pip_install([GENERIC_NUMPY], check=True)

    pip_install(COMMON_PACKAGES_BEFORE_ULTRALYTICS, check=False)
    pip_install([OPENCV_PACKAGE], check=False)

    # Install ultralytics without dependency solving so it cannot replace the
    # Jetson torch/numpy stack with incompatible versions.
    run(
        pip_cmd() + ["install", "--no-cache-dir", "--no-deps", ULTRALYTICS_PACKAGE],
        check=False,
    )

    if is_jetson:
        # Put NumPy back exactly where we want it after any dependency operation.
        pip_install([JETSON_NUMPY], check=True)


# =============================================================================
# Verification
# =============================================================================

def verify_import(import_name: str) -> tuple[bool, str]:
    code = f"""
try:
    import {import_name}
    print(getattr({import_name}, "__version__", "ok"))
except Exception as e:
    print("FAILED:", repr(e))
    raise SystemExit(1)
"""
    result = run_capture([sys.executable, "-c", code], env=os.environ.copy())
    return result.returncode == 0, result.stdout.strip()


def verify_torch_cuda_conv(*, strict: bool) -> bool:
    print()
    print("=" * 80)
    print("Verifying PyTorch CUDA/cuDNN Conv2d")
    print("=" * 80)

    code = r"""
import os
import torch

print("torch:", torch.__version__)
print("torch file:", torch.__file__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", torch.version.cuda)
print("cudnn version:", torch.backends.cudnn.version())
print("cudnn enabled:", torch.backends.cudnn.enabled)
print("device count:", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")

print("device:", torch.cuda.get_device_name(0))

# Force a real cuDNN-backed convolution.
torch.backends.cudnn.enabled = True

x = torch.randn(1, 3, 640, 640, device="cuda")
conv = torch.nn.Conv2d(3, 16, 3).cuda()
y = conv(x)
torch.cuda.synchronize()

print("conv test OK:", tuple(y.shape))
"""

    result = run_capture([sys.executable, "-c", code], env=os.environ.copy())
    print(result.stdout.rstrip())

    ok = result.returncode == 0

    if strict and not ok:
        raise SystemExit(
            "\nERROR: PyTorch installed/imported, but a real CUDA cuDNN Conv2d failed.\n"
            "FastSAM will not run correctly until this passes.\n"
            "Do not continue with this environment.\n"
        )

    return ok


def verify_everything(*, is_jetson: bool) -> None:
    print()
    print("=" * 80)
    print("Package verification")
    print("=" * 80)

    modules = [
        ("numpy", "numpy"),
        ("cv2", "cv2"),
        ("PIL", "PIL"),
        ("yaml", "yaml"),
        ("speech_recognition", "speech_recognition"),
        ("timm", "timm"),
        ("transformers", "transformers"),
        ("ultralytics", "ultralytics"),
        ("pynput", "pynput"),
        ("skfuzzy", "skfuzzy"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("torchaudio", "torchaudio"),
    ]

    for import_name, label in modules:
        ok, msg = verify_import(import_name)
        status = msg if ok else f"FAILED: {msg}"
        print(f"{label:22s}: {status}")

    if is_jetson:
        verify_torch_cuda_conv(strict=True)


# =============================================================================
# Final notes
# =============================================================================

def print_final_notes(info: dict) -> None:
    print()
    print("=" * 80)
    print("Setup complete")
    print("=" * 80)

    if info["jetson"]["is_jetson"]:
        print()
        print("Jetson expected final stack:")
        print("  numpy      : 1.26.4")
        print("  torch      : 2.8.0")
        print("  torchvision: 0.23.0")
        print("  torchaudio : 2.8.0")
        print("  CUDA       : 12.6")
        print("  cuDNN      : system JetPack cuDNN 9.3.x")
        print()
        print("The setup verified a real CUDA cuDNN Conv2d.")
        print("If you open a new shell, reactivate the venv:")
        print("  source seggy_tracking/bin/activate")

    print()
    print("Run:")
    print("  python3 vid_track.py")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    info = detect_platform()
    print_platform(info)

    if platform.system().lower() != "linux":
        raise SystemExit("This setup.py is intended for Linux systems.")

    apt_install_if_available(info)
    upgrade_pip()
    clean_conflicting_python_packages()

    is_jetson = bool(info["jetson"]["is_jetson"])

    if is_jetson:
        torch_ok = install_torch_for_jetson(info)
    else:
        torch_ok = install_torch_generic()

    if not torch_ok:
        raise SystemExit(
            "\nERROR: Could not install a working PyTorch stack for this device.\n"
            "The setup is stopping instead of leaving a broken environment.\n"
        )

    install_common_python_packages(is_jetson=is_jetson)

    # Re-verify after installing Ultralytics/common deps, because dependency
    # installs are where torch/numpy/opencv often get accidentally changed.
    verify_everything(is_jetson=is_jetson)

    print_final_notes(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())