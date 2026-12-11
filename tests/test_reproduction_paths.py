from fraud.paths import REPORT_NAME, generated_report_dir, run_root


def touch(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_published_checkout_with_no_training_cache_starts_separate_run(tmp_path):
    for name in (
        f"reports/{REPORT_NAME}", "reports/document_verification.json",
        "reports/selection.json", "reports/finalization.json",
    ):
        touch(tmp_path, name)
    output = tmp_path / "artifacts/reproduction"
    assert run_root(tmp_path) == output
    assert generated_report_dir(output) == output / "reports"
    touch(output, "reports/selection.json")
    assert run_root(tmp_path) == output
    assert (tmp_path / "reports/finalization.json").exists()


def test_packaged_snapshot_leaves_active_report_directory_free(tmp_path):
    touch(tmp_path, f"实验报告/{REPORT_NAME}")
    touch(tmp_path, "实验报告/selection.json")
    assert run_root(tmp_path) == tmp_path
    assert generated_report_dir(tmp_path) == tmp_path / "reports"


def test_existing_run_can_be_verified_without_overwriting_published_report(tmp_path):
    for name in (
        f"reports/{REPORT_NAME}", "reports/document_verification.json", "reports/selection.json",
        "artifacts/splits.parquet", "artifacts/splits.json", "artifacts/selected_oof.parquet",
        "artifacts/evaluation/holdout_predictions.parquet", "artifacts/final/manifest.json",
        "submissions/round1_best.csv",
    ):
        touch(tmp_path, name)
    assert run_root(tmp_path) == tmp_path
    assert generated_report_dir(tmp_path) == tmp_path / "artifacts/generated_report"


def test_round2_blend_freezes_round1_and_rejects_later_changes(tmp_path, monkeypatch):
    import hashlib
    import json

    import pytest

    from fraud import neural_finalize

    reports = tmp_path / "reports/round2"
    monkeypatch.setattr(neural_finalize, "ROOT", tmp_path)
    monkeypatch.setattr(neural_finalize, "REPORTS", reports)
    for name in neural_finalize.ROUND1_FILES:
        touch(tmp_path, name)
    touch(tmp_path, "reports/round2/selection.json")
    (reports / "selection.json").write_text('{"weights":{"tree_round1":1.0}}', encoding="utf-8")

    assert neural_finalize.blend()["weights"] == {"tree_round1": 1.0}
    protocol = json.loads((reports / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["reports/selection.json"]["sha256"] == hashlib.sha256(b"").hexdigest()
    (tmp_path / "reports/selection.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="首轮冻结文件发生变化"):
        neural_finalize.blend()
