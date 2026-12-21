"""Use the original compiler setup to launch a revision script."""
from pathlib import Path
import subprocess
import sys
import reproduce

if __name__ == "__main__":
    allowed = ("check_return.py", "recycle.py", "cross.py")
    if len(sys.argv)<2 or sys.argv[1] not in allowed:
        raise SystemExit("Choose one of " + ", ".join(allowed) + " followed by its arguments.")
    root = Path(__file__).resolve().parent
    script = root / "manuscript/contact_feedback/revision" / sys.argv[1]
    reproduce.compiler(root / "model")
    subprocess.run([sys.executable, "-B", str(script), *sys.argv[2:]], check=True)
