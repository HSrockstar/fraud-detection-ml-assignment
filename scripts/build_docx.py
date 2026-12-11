"""从上次报告提取的原生样式模板构建分类报告；用文档运行时执行。"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.shared import Inches
from lxml import etree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud.paths import PROJECT_ROOT, REPORT_NAME, generated_report_dir, run_root

ROOT = run_root(PROJECT_ROOT)
REFERENCE = PROJECT_ROOT / "作业要求/分类实验报告样式模板.docx"
REPORTS = generated_report_dir(ROOT)
OUTPUT = REPORTS / REPORT_NAME
QA = ROOT / "artifacts/document_qa"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
NS = {"w": W, "m": M, "r": R, "a": "http://schemas.openxmlformats.org/drawingml/2006/main", "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"}


def el(name, **attrs):
    item = ET.Element(f"{{{W}}}{name}")
    for key, value in attrs.items():
        item.set(f"{{{W}}}{key}", str(value))
    return item


def xml_bytes(item):
    return ET.tostring(item, encoding="UTF-8", xml_declaration=True, standalone=True)


def math_run(text):
    run = ET.Element(f"{{{M}}}r")
    props = el("rPr"); props.append(el("rFonts", ascii="Cambria Math", hAnsi="Cambria Math"))
    props.append(el("sz", val=24)); run.append(props)
    ET.SubElement(run, f"{{{M}}}t").text = text
    return run


def fraction(top, bottom):
    node = ET.Element(f"{{{M}}}f")
    ET.SubElement(node, f"{{{M}}}num").append(math_run(top))
    ET.SubElement(node, f"{{{M}}}den").append(math_run(bottom))
    return node


def equation_nodes(text):
    # 简单结构公式使用原生分式；上下标字符与数学字体在 Word 渲染中复核。
    if text.startswith("pᵢ ="):
        return [math_run("pᵢ = σ(wᵀxᵢ + b) = "), fraction("1", "1 + exp(−wᵀxᵢ − b)")]
    if text.startswith("Precision ="):
        return [math_run("Precision = "), fraction("TP", "TP + FP"), math_run("     Recall = "), fraction("TP", "TP + FN")]
    if text.startswith("F1 ="):
        return [math_run("F1 = "), fraction("2 × Precision × Recall", "Precision + Recall")]
    if text.startswith("J(w,b)"):
        return [math_run("J(w,b) = −"), fraction("1", "n"), math_run("Σᵢ[yᵢ ln pᵢ + (1−yᵢ) ln(1−pᵢ)] + "), fraction("‖w‖²", "2Cn")]
    if text.startswith("g ="):
        return [math_run("g = "), fraction("Xᵀ(p−y)", "n"), math_run(" + "), fraction("Dθ", "Cn")]
    if text.startswith("H ="):
        return [math_run("H = "), fraction("Xᵀdiag[pᵢ(1−pᵢ)]X", "n"), math_run(" + "), fraction("D", "Cn")]
    raise ValueError(f"未定义的公式：{text}")


def main():
    QA.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(REFERENCE) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    document = ET.fromstring(parts["word/document.xml"])
    body = document.find("w:body", NS)
    roles = ["title", "subtitle", "h1", "h2", "body", "h3", "table_caption", "figure_caption", "reference"]
    prototypes = dict(zip(roles, [copy.deepcopy(p) for p in body.findall("w:p", NS)]))
    team_prototype, table_prototype = [copy.deepcopy(t) for t in body.findall("w:tbl", NS)]
    section = copy.deepcopy(body.find("w:sectPr", NS))

    def paragraph(text, role="body", keep=False):
        source = prototypes[role]
        item = el("p")
        props = copy.deepcopy(source.find("w:pPr", NS))
        if props is None: props = el("pPr")
        for old in props.findall("w:keepNext", NS): props.remove(old)
        if keep or role in {"h1", "h2", "h3", "title", "subtitle", "table_caption"}:
            props.append(el("keepNext"))
        props.append(el("widowControl", val=1))
        item.append(props)
        run = el("r")
        rp = source.find("w:r/w:rPr", NS)
        if rp is not None: run.append(copy.deepcopy(rp))
        for i, line in enumerate(str(text).split("\n")):
            if i: run.append(el("br"))
            token = el("t"); token.text = line
            token.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); run.append(token)
        item.append(run)
        return item

    def table(block):
        headers, rows = block["headers"], block["rows"]
        team = headers[0] == "姓名 / 学号"
        source = team_prototype if team else table_prototype
        n = len(headers)
        if team: widths = [1984, 7087]
        elif headers[0] == "方法": widths = [1600, 4200, 3271]
        elif headers[0] == "数据范围": widths = [2600, 1400, 5071]
        elif headers[0] == "比赛融合方案": widths = [5050, 2450, 1571]
        elif n == 2: widths = [4500, 4571]
        elif n == 3: widths = [4400, 2350, 2321]
        else: widths = [2700] + [int(6371/(n-1))]*(n-1)
        widths[-1] = 9071 - sum(widths[:-1])
        result = el("tbl"); result.append(copy.deepcopy(source.find("w:tblPr", NS)))
        grid = el("tblGrid")
        for width in widths: grid.append(el("gridCol", w=width))
        result.append(grid)
        proto_rows = source.findall("w:tr", NS)
        for i, values in enumerate([headers] + rows):
            row = el("tr"); trprops = el("trPr"); trprops.append(el("cantSplit"))
            if i == 0: trprops.append(el("tblHeader"))
            row.append(trprops)
            source_cells = proto_rows[0 if i == 0 else 1].findall("w:tc", NS)
            for j, (width, text) in enumerate(zip(widths, values)):
                original_cell = source_cells[min(j, len(source_cells)-1)]
                cell = el("tc"); cp = copy.deepcopy(original_cell.find("w:tcPr", NS))
                cp.find("w:tcW", NS).set(f"{{{W}}}w", str(width))
                borders = cp.find("w:tcBorders", NS)
                for border in list(borders): borders.remove(border)
                for edge in ["top", "left", "bottom", "right"]:
                    is_rule = (i == 0 and edge in {"top", "bottom"}) or (i == len(rows) and edge == "bottom")
                    borders.append(el(edge, val="single" if is_rule else "nil", sz=4 if i == 0 and edge == "bottom" else 8, color="000000"))
                cell.append(cp)
                text = str(text).replace(" / ", "\n") if team and i > 0 else str(text)
                item = paragraph(text)
                pp = copy.deepcopy(original_cell.find("w:p/w:pPr", NS))
                if pp is None: pp = el("pPr")
                for tag in ["keepNext", "jc", "ind"]:
                    for old in pp.findall("w:"+tag, NS): pp.remove(old)
                if i == 0 or ((block.get("keep_together") or len(rows) <= 4) and i < len(rows)):
                    pp.append(el("keepNext"))
                pp.append(el("jc", val="left" if j == 0 or team or headers[0] == "方法" or (headers[0] == "数据范围" and j == 2) else "center"))
                pp.append(el("ind", firstLine=0))
                item.remove(item.find("w:pPr", NS)); item.insert(0, pp)
                run = item.find("w:r", NS)
                for old in run.findall("w:rPr", NS):run.remove(old)
                rp = el("rPr"); rp.append(el("sz", val=21)); rp.append(el("szCs", val=21))
                if i == 0: rp.append(el("b"))
                run.insert(0,rp)
                cell.append(item); row.append(cell)
            result.append(row)
        return result

    for child in list(body): body.remove(child)
    relationships = ET.fromstring(parts["word/_rels/document.xml.rels"])
    content_types = ET.fromstring(parts["[Content_Types].xml"])
    if not any(x.get("Extension") == "png" for x in content_types):
        ET.SubElement(content_types, f"{{{CT}}}Default", Extension="png", ContentType="image/png")
    blocks = json.loads((REPORTS / "report_content.json").read_text(encoding="utf-8"))
    scratch = Document()
    is_reference = False
    for i, block in enumerate(blocks):
        kind = block["type"]
        if kind in {"title", "subtitle"}: body.append(paragraph(block["text"], kind))
        elif kind == "heading":
            is_reference = block["text"] == "参考文献"
            item = paragraph(block["text"], f"h{block['level']}")
            if is_reference: item.find('w:pPr', NS).append(el('pageBreakBefore'))
            body.append(item)
        elif kind == "paragraph":
            followed_by_equation = i + 1 < len(blocks) and blocks[i + 1]['type'] == 'equation'
            body.append(paragraph(block["text"], "reference" if is_reference else "body", keep=followed_by_equation))
        elif kind == "table":
            if block.get("caption"): body.append(paragraph(block["caption"], "table_caption"))
            body.append(table(block))
        elif kind == "equation":
            item = el("p"); pp = el("pPr"); pp.append(el("jc", val="center"))
            if i + 1 < len(blocks) and blocks[i + 1]['type'] == 'equation': pp.append(el('keepNext'))
            pp.append(el("spacing", before=40, after=60, line=360, lineRule="atLeast")); item.append(pp)
            math = ET.SubElement(item, f"{{{M}}}oMath")
            for node in equation_nodes(block['text']): math.append(node)
            body.append(item)
        elif kind == "figure":
            path = REPORTS / block["path"]
            image = scratch.add_paragraph(); image.add_run().add_picture(str(path), width=Inches(6.0))
            item = copy.deepcopy(image._p)
            pp = el("pPr"); pp.append(el("jc", val="center")); pp.append(el("keepNext"))
            pp.append(el("spacing", before=80, after=0, line=240, lineRule="auto")); item.insert(0,pp)
            rid, name = f"rIdReport{i}", f"report_{i}.png"
            for blip in item.findall(".//a:blip", NS): blip.set(f"{{{R}}}embed", rid)
            for prop in item.findall(".//wp:docPr", NS): prop.set("id", str(i+100)); prop.set("descr", block["caption"])
            ET.SubElement(relationships, f"{{{REL}}}Relationship", Id=rid, Type=R+"/image", Target="media/"+name)
            parts["word/media/"+name] = path.read_bytes()
            body.append(item); body.append(paragraph(block["caption"], "figure_caption"))
        else: raise ValueError(f"未知内容块类型：{kind}")
    body.append(section)
    settings = ET.fromstring(parts['word/settings.xml'])
    for old in settings.findall('w:updateFields', NS):settings.remove(old)
    settings.append(el('updateFields', val='true'))
    for name, value in [('word/document.xml', document), ('word/_rels/document.xml.rels', relationships),
                        ('[Content_Types].xml', content_types), ('word/settings.xml', settings)]:
        parts[name] = xml_bytes(value)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items(): z.writestr(name,data)
    allowed = {'word/document.xml', 'word/_rels/document.xml.rels', '[Content_Types].xml', 'word/settings.xml'}
    with zipfile.ZipFile(REFERENCE) as original, zipfile.ZipFile(OUTPUT) as final:
        preserved = [name for name in original.namelist() if name not in allowed]
        assert all(original.read(name) == final.read(name) for name in preserved)
    (QA / 'template-fidelity.json').write_text(json.dumps({'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        'preserved_parts':preserved,'passed':True}, ensure_ascii=False, indent=2),encoding='utf-8')
    print(OUTPUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
