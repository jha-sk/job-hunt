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


def test_pragma_suppresses_phone_and_email_but_not_denied(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    phone = "+9" + "1 9876" + "5 43210"
    (tree / "a.txt").write_text(
        f"call {phone}  # leak-scan: allow\n"
        "mail bob@" + "corp.io  # leak-scan: allow\n"
        "secret corp thing  # leak-scan: allow\n"
    )
    deny = tmp_path / "deny.txt"
    deny.write_text("secret corp\n")

    result = run_scan(tree, deny)

    assert result.returncode == 1
    assert result.stdout.splitlines() == ["a.txt:3: denied"]


def test_phone_exempt_globs_skip_phone_but_not_email_or_deny(tmp_path):
    tree = tmp_path / "tree"
    (tree / "tests" / "fixtures").mkdir(parents=True)
    (tree / "evals" / "gold").mkdir(parents=True)
    phone = "+9" + "1 9876" + "5 43210"
    (tree / "tests" / "fixtures" / "f.json").write_text(f"{phone}\nbob@" + "corp.io\nsecret corp\n")
    (tree / "evals" / "gold" / "g.json").write_text(f"{phone}\n")
    deny = tmp_path / "deny.txt"
    deny.write_text("secret corp\n")

    result = run_scan(tree, deny)

    assert sorted(result.stdout.splitlines()) == [
        "tests/fixtures/f.json:2: email",
        "tests/fixtures/f.json:3: denied",
    ]


def test_real_repo_tree_has_no_findings(tmp_path):
    deny = tmp_path / "deny.txt"
    deny.write_text("")

    result = run_scan(REPO_ROOT, deny)

    assert result.returncode == 0, result.stdout
