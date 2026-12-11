"""正式报告与课程复现运行的路径约定。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data/raw"
REPORT_NAME = "信用卡欺诈预测_分类实验报告.docx"


def has_published_report(project: Path) -> bool:
    reports = project / "reports"
    return all((reports / name).is_file() for name in (REPORT_NAME, "document_verification.json"))


def run_root(project: Path) -> Path:
    if has_published_report(project) and (project / "reports/selection.json").is_file():
        required = (
            "artifacts/splits.parquet", "artifacts/splits.json", "artifacts/selected_oof.parquet",
            "artifacts/evaluation/holdout_predictions.parquet", "artifacts/final/manifest.json",
            "submissions/round1_best.csv",
        )
        if not all((project / name).is_file() for name in required):
            # Git 有发布快照，训练产物被忽略。将新执行写到可续跑的独立目录。
            return project / "artifacts/reproduction"
    return project


def generated_report_dir(root: Path) -> Path:
    if has_published_report(root):
        return root / "artifacts/generated_report"
    return root / "reports"
