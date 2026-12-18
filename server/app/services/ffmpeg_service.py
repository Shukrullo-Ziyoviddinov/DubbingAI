import subprocess


def version(executable):
    try:
        result = subprocess.run([executable, "-version"], capture_output=True, timeout=4, check=True)
        return result.stdout.decode(errors="replace").splitlines()[0][:100]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
