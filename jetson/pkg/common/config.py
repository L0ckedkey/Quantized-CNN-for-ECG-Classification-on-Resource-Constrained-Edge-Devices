from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_DIR = ROOT / "physionet"
DB_PATHS = {"mitdb": DB_DIR / "mitdb", "svdb": DB_DIR / "svdb"}


AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
BEAT_SYMBOLS = set(AAMI_MAP)


CLASSES = ["N", "S", "V", "F"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
