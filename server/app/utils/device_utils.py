import platform
import subprocess
import psutil
from app.core.config import settings
from app.services.ffmpeg_service import version


def system_info():
    command = (["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"]
               if platform.system() == "Windows" else ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    try:
        gpu = subprocess.check_output(command, timeout=6, stderr=subprocess.DEVNULL).decode(errors="replace").splitlines()
    except (OSError, subprocess.SubprocessError):
        gpu = []
    if not gpu and platform.system() == "Windows":
        import winreg
        key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as base:
                for i in range(winreg.QueryInfoKey(base)[0]):
                    name = winreg.EnumKey(base, i)
                    if name.isdigit():
                        try:
                            with winreg.OpenKey(base, name) as device:
                                gpu.append(winreg.QueryValueEx(device, "DriverDesc")[0])
                        except OSError:
                            continue
        except OSError:
            pass
    return dict(python=platform.python_version(), cpu=platform.processor(), threads=psutil.cpu_count(),
                ramGiB=round(psutil.virtual_memory().total/2**30, 1), gpu=gpu,
                ffmpeg=version(settings.ffmpeg_path), ffprobe=version(settings.ffprobe_path))

