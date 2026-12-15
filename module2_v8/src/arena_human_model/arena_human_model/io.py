from pathlib import Path
import json,os
ROOT = Path(__file__).resolve().parents[3]
DATA=Path(os.environ.get("ARENA_V8_DATA", ROOT.parent / ".cache" / "module2_v8"))
def read_json(path):
    return json.loads(Path(path).read_text())
