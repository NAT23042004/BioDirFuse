import subprocess


def test_train_cli_help_lists_config():
    out = subprocess.run(
        ["uv", "run", "biodirfuse-train", "--help"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0
    assert "--config" in out.stdout

def test_train_cli_runs_bounded_mock(tmp_path):
    # A tiny bounded run on the mock config must complete and exit 0.
    r = subprocess.run(
        ["uv", "run", "biodirfuse-train", "--config", "configs/mock/template.yaml",
         "--num-epochs", "1", "--max-train-batches", "1", "--max-eval-queries", "1",
         "--save-dir", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
