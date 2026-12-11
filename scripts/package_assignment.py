"""打包报告、源码和复现说明；排除凭据、环境、原始数据与模型缓存。"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def matches_report_text(path: Path, expected_hash: str | None) -> bool:
    data = path.read_bytes()
    lf = data.replace(b"\r\n", b"\n")
    # Git 检出时可能转换文本换行，核验应接受相同内容的 LF 和 CRLF 文件。
    return any(hashlib.sha256(payload).hexdigest() == expected_hash
               for payload in (data, lf, lf.replace(b"\n", b"\r\n")))


def main():
    for name in ["reports/verification.json", "reports/document_verification.json", "reports/信用卡欺诈预测_分类实验报告.docx"]:
        if not (ROOT / name).exists():
            raise SystemExit(f"缺少交付核验文件：{name}")
    verification = json.loads((ROOT / "reports/verification.json").read_text(encoding="utf-8"))
    if not verification.get("passed"):
        raise SystemExit("实验核验未通过，暂不更新作业包。")
    document_check = json.loads((ROOT / "reports/document_verification.json").read_text(encoding="utf-8"))
    document_hash = hashlib.sha256((ROOT / "reports/信用卡欺诈预测_分类实验报告.docx").read_bytes()).hexdigest()
    if (not document_check.get("passed") or document_check.get("docx_sha256") != document_hash
            or document_check.get("pages", 16) > 15
            or document_check.get("visually_reviewed_pages") != list(range(1, document_check["pages"] + 1))):
        raise SystemExit("当前报告尚未完成全部页面核验，或超过 15 页，暂不更新作业包。")
    for field, path in (
        ("content_source_sha256", ROOT / "reports/report_content.json"),
        ("markdown_sha256", ROOT / "reports/实验报告.md"),
    ):
        if not matches_report_text(path, document_check.get(field)):
            raise SystemExit(f"报告版本与文档核验不一致：{path.name}")
    team=json.loads((ROOT / "configs/team.json").read_text(encoding="utf-8"))
    filename="分类作业_"+"_".join(f"{m['name']}_{m['student_id']}" for m in team)+".zip"
    output=ROOT / "outputs";output.mkdir(exist_ok=True)
    files=[]
    for folder in ["src", "scripts", "configs", "tests", "docs", "reports", "prompts", "作业要求"]:
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    experiment_dir = ROOT / "experiments/s6e11"
    files.extend(p for p in experiment_dir.iterdir()
                 if p.is_file() and (p.suffix in {".py", ".md"} or p.name == "public_blend_45_45_10.csv"))
    files.extend(ROOT / name for name in ["README.md", "pytest.ini", ".gitignore", ".gitattributes"])
    files.extend(ROOT.glob("requirements*.txt"))
    if (ROOT/"reports/round2/selection.json").exists():
        record=ROOT/"reports/round2/verification.json"
        if not record.exists() or not json.loads(record.read_text(encoding="utf-8"))["passed"]:
            raise SystemExit("第二轮实验尚未通过核验，暂不更新作业包。")
    archive=output / filename
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(set(files)):
            relative = path.relative_to(ROOT)
            # 报告快照与运行缓存分开，解压后 all 可重新训练，不能误复用缺失的模型。
            target = (Path("实验报告") / Path(*relative.parts[1:])) if relative.parts[0] == "reports" else relative
            z.write(path,target.as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():
            assert not any(part in {".venv","data","artifacts",".git"} for part in Path(name).parts)
            assert Path(name).name not in {"kaggle.json",".env"}
    with archive.open("rb") as stream: digest=hashlib.file_digest(stream,"sha256").hexdigest()
    (output / "package_manifest.json").write_text(json.dumps({"file":filename,"bytes":archive.stat().st_size,"sha256":digest,"files":len(set(files)),"data_recovery":"按 README 恢复数据，运行 scripts/run.py all 重建课程主实验，再按第二轮步骤训练神经网络。后续五折脚本另见 experiments/s6e11/README.md。","public_predictions":"包含最高分公开融合 CSV、来源说明和 API 核验记录；该轮训练缓存与外部模型文件不在包内。","contributions":"按最新版报告列出四名成员及分工。" if all(m["contribution"].strip() for m in team) else "分工待补齐。"},ensure_ascii=False,indent=2),encoding="utf-8")
    print(archive)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
