import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "leak_scan.py"


def run_scan(target: Path, deny_file: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(target), "--deny-file", str(deny_file)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_leak_scan_flags_phone_and_db(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    # Split so this source file does not itself contain a phone-shaped literal.
    phone = "+9" + "1 9876" + "5 43210"
    (tree / "notes.txt").write_text(f"call me at {phone}\n")
    (tree / "state.db").write_bytes(b"SQLite format 3\x00")
    deny = tmp_path / "deny.txt"
    deny.write_text("")

    result = run_scan(tree, deny)

    assert result.returncode == 1
    assert "notes.txt:1: phone" in result.stdout
    assert "state.db" in result.stdout


def test_leak_scan_flags_uppercase_db_suffix(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "STATE.DB").write_bytes(b"SQLite format 3\x00")
    deny = tmp_path / "deny.txt"
    deny.write_text("")

    result = run_scan(tree, deny)

    assert result.returncode == 1
    assert "STATE.DB:0: db-file" in result.stdout


def test_leak_scan_passes_clean_tree(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "README.md").write_text("contact: someone@example.com\n")
    (tree / "code.py").write_text("print('hello')\n")
    deny = tmp_path / "deny.txt"
    deny.write_text("Secret Corp\n")

    result = run_scan(tree, deny)

    assert result.returncode == 0, result.stdout
    assert result.stdout == ""
