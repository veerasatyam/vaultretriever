"""The rule that keeps the design honest: nothing under server/ imports the
device key vault, the decoder or the device module."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"app", "app.keyvault", "app.device", "vault.decode"}


def imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return out


def test_server_never_imports_device_code():
    for f in (ROOT / "server").glob("*.py"):
        bad = {m for m in imports(f) if m in FORBIDDEN or m.startswith("app.")}
        assert not bad, f"{f.name} imports {bad}"


def test_pipeline_has_no_secret_key_access():
    for f in list((ROOT / "vault" / "he").glob("*.py")) + [ROOT / "vault" / "pipeline.py"]:
        src = f.read_text()
        assert ".sk" not in src and "secret" not in src.lower().replace("secret key", ""), f.name
