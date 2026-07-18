import json
import subprocess


def test_infer_cli_help():
    r = subprocess.run(["uv", "run", "biodirfuse-infer", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--entity" in r.stdout and "--relation" in r.stdout


def test_infer_cli_json_on_mock():
    # No checkpoint -> random init; we only assert the CLI plumbs a query to ranked output.
    r = subprocess.run(
        ["uv", "run", "biodirfuse-infer", "--config", "configs/mock/template.yaml",
         "--entity", "disease1", "--relation", "disease_gene", "--top-k", "3", "--json"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    rows = json.loads(r.stdout)
    assert isinstance(rows, list) and len(rows) <= 3
    assert {"rank", "candidate", "score"} <= set(rows[0].keys())
