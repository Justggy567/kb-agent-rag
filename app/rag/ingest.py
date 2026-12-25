
"""文档接入：解析（PDF/DOCX/MD/TXT）-> 清洗 -> 语义+递归分块 -> 二元组 -> 向量化 -> 入库。

核心设计：
1. 兼容真实法规 PDF（PyMuPDF 去页眉页脚、去中文幽灵空格、跨页条款自动缝合且保留起始页码）
2. 兼容规范 Markdown / DOCX（维护多级章节路径栈，不劈断 Markdown 表格与代码块）
3. 语义优先 + 递归兜底：优先按"第X条"/小节整块切分，超过 800 字按段落/表行/句子递归切分并保留 100 字重叠
4. 关键词检索工具：提供中文二元组分词、阿拉伯/中文条号双向扩展与安全 OR-tsquery 构造
"""

from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
from pathlib import Path
import re

import pymupdf
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.config import settings
from app.db import close_pool, init_pool, pool
from app.llm import embed_with_ollama

CHUNK_SIZE = 800          # 目标字符数(单块目标上限)
CHUNK_OVERLAP = 100        # 相邻块重叠字符快
MAX_CHARS_PER_REQUEST = 6000



# ---------------------------------------------------------------
# 结构与清洗正则
# ---------------------------------------------------------------
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MD_HR_RE = re.compile(r"^[-*_]{3,}\s*$")
WORD_HEADING_RE = re.compile(r"^(?:heading|标题)\s*(\d+)?", re.IGNORECASE)

# 法律、法规、规章、司法解释自动等条文的开头，中文/阿拉伯数字都支持（用于PDF\DOCX 无markdown标记自动构建层次结构）

PART_RE = re.compile(r"^第[一二三四五六七八九十百零〇\d]+编(?:\s|$|：|:)")
CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百零〇\d]+章(?:\s|$|：|:)")
SECTION_RE = re.compile(r"^第[一二三四五六七八九十百零〇\d]+节(?:\s|$|：|:)")
ARTICLE_RE = re.compile(r"^(第[一二三四五六七八九十百零〇\d]+条)(.*)$")
LIST_ITEM_RE = re.compile(
    r"^(?:[-*+]\s+|\d+[.、)）]\s*|[（(][一二三四五六七八九十\d]+[)）]\s*|[一二三四五六七八九十]+、)"
)

# 页码噪点正则
PAGE_NO_PATTERNS = [
    re.compile(r"^[-—–·\s]*\d{1,5}[-—–·\s]*$"),
    re.compile(r"^第\s*\d{1,5}\s*页(?:\s*[/／]\s*共?\s*\d{1,5}\s*页?)?$"),
    re.compile(r"^\d{1,5}\s*[/／]\s*\d{1,5}$"),
    re.compile(r"^page\s+\d{1,5}(?:\s+of\s+\d{1,5})?$", re.IGNORECASE),
]

# 中文幽灵空格规整（只消汉字/中文标点间空格，保留英文单词间空格）
_CJK = r"\u4e00-\u9fff"
_CJK_PUNCT = r"，。、；：！？（）《》“”‘’【】—"
_CJK_SPACE_RE = re.compile(rf"(?<=[{_CJK}{_CJK_PUNCT}])[\t ]+(?=[{_CJK}{_CJK_PUNCT}])")
_ART_NUM_SPACE_L = re.compile(r"(?<=第)[\t ]+(?=[\d一二三四五六七八九十百零〇])")
_ART_NUM_SPACE_R = re.compile(r"(?<=[\d一二三四五六七八九十百零〇])[\t ]+(?=[编章节条款项])")
_END_PUNCT_RE = re.compile(r"[。！？；：.!?;:）」》\"'】]$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")


# 自然语言提问常见虚词（构造 OR 查询前剔除，减少噪声召回）
_QUERY_FILLER_RE = re.compile(
    r"(请问一下|请问|告诉我|帮我查一下|帮我|怎么规定(?:的)?|是怎么|怎么样|怎么|是什么|什么|如何|哪些|有没有|是否|可以吗|吗|呢|吧|啊|呀)"
)


# ---------------------------------------------------------------
# 阿拉伯数字 <-> 中文条号双向转换（支持 1 ~ 9999）
# ---------------------------------------------------------------
_CN_DIGITS = "零一二三四五六七八九"
_CN_CHAR_TO_NUM = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}

def int_to_cn(n: int) -> str:
    """将 1~9999 的正整数转为规范中文数字（如 25 -> '二十五'，115 -> '一百一十五'）。"""
    if not (1 <= n <= 9999):
        raise ValueError("只支持 1~9999 的整数")
    if n < 10:
        return _CN_DIGITS[n]
    parts: list[str] = []
    for unit, char in zip((1000, 100, 10), "千百十"):
        digit, n = divmod(n, unit)
        if digit:
            parts.append(_CN_DIGITS[digit] + char)
        elif parts and parts[-1] != "零":
            parts.append("零")
    if n:
        parts.append(_CN_DIGITS[n])
    res = "".join(parts).rstrip("零")
    return res[1:] if res.startswith("一十") else res


def cn_to_int(s: str) -> int:
    """将中文数字转为整数（如 '二十五' -> 25，'十二' -> 12）。"""
    if not s:
        raise ValueError("空字符串无法转换")
    if s.isdigit():
        val = int(s)
        if 1 <= val <= 9999:
            return val
        raise ValueError("转换结果不在 1~9999 范围内")

    total = 0
    num = 0
    for ch in s:
        if ch in _CN_CHAR_TO_NUM:
            num = _CN_CHAR_TO_NUM[ch]
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if num == 0 and unit == 10:
                num = 1
            total += num * unit
            num = 0
        else:
            raise ValueError(f"无法识别的中文数字字符：{ch}")
    total += num
    if not (1 <= total <= 9999):
        raise ValueError("转换结果不在 1~9999 范围内")
    return total


def expand_article_refs(text: str) -> str:
    """双向扩展条款编号，兼容 '第25条' / '第 25 条' 与 '第二十五条' 互相命中。"""
    # 先把带空格的阿拉伯条号规整为紧凑形式（如 '第 25 条' -> '第25条'），避免拆出单字噪声
    normalized = re.sub(r"第\s*(\d{1,4})\s*([编章节条])", r"第\1\2", text)
    extras: list[str] = []

    for m in re.finditer(r"第(\d{1,4})([编章节条])", normalized):
        val = int(m.group(1))
        if 1 <= val <= 9999:
            extras.append(f"第{val}{m.group(2)}")
            extras.append(f"第{int_to_cn(val)}{m.group(2)}")

    for m in re.finditer(r"第\s*([一二三四五六七八九十百零〇]+)\s*([编章节条])", normalized):
        try:
            val = cn_to_int(m.group(1))
            extras.append(f"第{m.group(1)}{m.group(2)}")
            extras.append(f"第{val}{m.group(2)}")
        except ValueError:
            continue

    if not extras:
        return normalized
    return f"{normalized} {' '.join(dict.fromkeys(extras))}"


# ---------------------------------------------------------------
# 分词与 PostgreSQL tsquery 构造
# ---------------------------------------------------------------
_ARTICLE_NUM_TOKEN_RE = re.compile(r"^第\d{1,4}[编章节条]$")
_BIGRAM_TOKEN_RE = re.compile(
    r"第\d{1,4}[编章节条]|[\u4e00-\u9fff]+|\d+\.\d+|[A-Za-z0-9]+"
)
_SAFE_TSQ_TERM_RE = re.compile(
    r"第\d{1,4}[编章节条]|[\u4e00-\u9fff]+|\d+\.\d+|[a-z0-9]+"
)
_QUERY_SINGLE_CJK_STOP = frozenset(
    "第条章节编款的了和与及或是在有为对以按从到被把将可应须算呢吗吧啊呀"
)


def to_bigram(text: str) -> str:
    """把中文切成二元组，阿拉伯条号（如 第25条）及英文/数字按整体词保留。

    "退货窗口是三十天" -> "退货 货窗 窗口 口是 是三 三十 十天"
    "第25条销售额"   -> "第25条 销售 售额"（避免拆成单字 "第" "25" "条" 污染倒排索引）
    """
    out: list[str] = []
    for token in _BIGRAM_TOKEN_RE.findall(text):
        if _ARTICLE_NUM_TOKEN_RE.match(token):
            out.append(token)
        elif re.match(r"[\u4e00-\u9fff]", token):
            if len(token) == 1:
                out.append(token)
            else:
                out.extend(token[i : i + 2] for i in range(len(token) - 1))
        else:
            out.append(token.lower())
    return " ".join(out)


def build_tsquery(query: str, max_terms: int = 64) -> str:
    """为自然语言查询构造安全的 OR tsquery，配合 ts_rank 实现高召回排序。"""
    expanded = expand_article_refs(query)
    cleaned = _QUERY_FILLER_RE.sub(" ", expanded)
    bigram_str = to_bigram(cleaned) or to_bigram(expanded)
    if not bigram_str.strip():
        return ""

    # 去重保序，并二次兜底确保不含任何 PostgreSQL tsquery 特殊符号；
    # 同时剔除高频单字结构虚词（如 "第"、"条"、"算"），降低 OR 查询噪声。
    safe_terms: list[str] = []
    fallback_terms: list[str] = []
    seen: set[str] = set()
    for term in bigram_str.split():
        if term in seen:
            continue
        if not _SAFE_TSQ_TERM_RE.fullmatch(term):
            continue
        seen.add(term)
        fallback_terms.append(term)
        if len(term) == 1 and term in _QUERY_SINGLE_CJK_STOP:
            continue
        safe_terms.append(term)
        if len(safe_terms) >= max_terms:
            break

    chosen = safe_terms or fallback_terms[:max_terms]
    return " | ".join(chosen)


# ---------------------------------------------------------------
# 文本清洗工具
# ---------------------------------------------------------------

def clean_pdf_line(line: str) -> str:
    """清洗 PDF 文本行：去页码噪点、去中文幽灵空格、去条号间多余空格。"""
    line = line.replace("\u00a0", " ").replace("\u3000", " ").replace("\u200b", "")
    line = line.strip()
    if any(pat.match(line) for pat in PAGE_NO_PATTERNS):
        return ""
    line = _CJK_SPACE_RE.sub("", line)
    line = _ART_NUM_SPACE_L.sub("", line)
    line = _ART_NUM_SPACE_R.sub("", line)
    line = re.sub(r"[\t ]{2,}", " ", line)
    return line

def _is_page_noise(line: str) -> bool:
    """判断 PDF 文本行是否为页码噪点。"""
    line = line.strip()
    if not line:
        return True
    if any(pat.match(line) for pat in PAGE_NO_PATTERNS):
        return True
    return False


def _normalize_for_hf(line: str) -> str:
    """将数字替换为 #，用于跨页检测动态页眉/页脚（如 '第 5 页'）。"""
    return re.sub(r"\d+", "#", line).strip()


def _legal_heading_info(line: str) -> tuple[int, str] | None:
    """识别无 Markdown 标记的法律/制度层级标题，返回 (level, title)。"""
    if PART_RE.match(line) and len(line) <= 60:
        return 1, line
    if CHAPTER_RE.match(line) and len(line) <= 60:
        return 2, line
    if SECTION_RE.match(line) and len(line) <= 60:
        return 3, line
    if m := ARTICLE_RE.match(line):
        # 法律正文常为 "第二十五条 劳动者..."，section 标题取 "第二十五条"（若整行很短则取整行）
        art_no = m.group(1)
        rest = m.group(2).strip()
        if rest and len(line) <= 24 and not _END_PUNCT_RE.search(line):
            return 4, f"{art_no} {rest}"
        return 4, art_no
    return None


def _format_section_path(stack: dict[int, str]) -> str:
    """拼接层级路径。Markdown 一级文档标题（level 0）仅在无子层级时保留。"""
    if not stack:
        return ""
    deeper = [(lvl, title) for lvl, title in sorted(stack.items()) if lvl > 0]
    if deeper:
        return " > ".join(title for _, title in deeper)
    return stack.get(0, "")


def _update_stack(stack: dict[int, str], level: int, title: str) -> str:
    for k in [k for k in stack if k >= level]:
        del stack[k]
    stack[level] = title
    return _format_section_path(stack)




# ---------------------------------------------------------------
# 多格式解析（PDF / DOCX / Markdown / TXT）
# ---------------------------------------------------------------
def parse_pdf(path: Path) -> list[dict]:
    """用 PyMuPDF 提取每页文本，去除页眉页脚与中文幽灵空格，并跨页缝合断行。"""
    raw_pages: list[tuple[int, float, list[tuple[float, float, str]]]] = []

    with pymupdf.open(path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            page_h = float(page.rect.height) or 1.0
            # get_text("blocks") 返回 (x0, y0, x1, y1, text, block_no, block_type)
            raw_blocks = [
                b for b in page.get_text("blocks")
                if b[6] == 0 and str(b[4]).strip()
            ]
            raw_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

            page_lines: list[tuple[float, float, str]] = []
            for b in raw_blocks:
                y0, y1, text = float(b[1]), float(b[3]), str(b[4])
                for raw_line in text.splitlines():
                    cleaned = clean_pdf_line(raw_line)
                    if cleaned:
                        page_lines.append((y0, y1, cleaned))
            raw_pages.append((page_idx, page_h, page_lines))

    # 1. 跨页统计页首（前 10%）/ 页尾（后 10%）高频重复文本，识别真实页眉页脚
    num_pages = len(raw_pages)
    hf_counter: Counter[str] = Counter()
    if num_pages >= 3:
        for _, page_h, lines in raw_pages:
            seen_on_page: set[str] = set()
            for y0, y1, line in lines:
                if y0 < page_h * 0.10 or y1 > page_h * 0.90:
                    norm = _normalize_for_hf(line)
                    if norm and len(norm) <= 60:
                        seen_on_page.add(norm)
            hf_counter.update(seen_on_page)
    hf_threshold = max(2, int(num_pages * 0.4))
    repeated_hf = {k for k, v in hf_counter.items() if v >= hf_threshold}

    # 2. 过滤页眉页脚与页码，保留 (line, page_no) 序列
    clean_stream: list[tuple[str, int]] = []
    for page_no, page_h, lines in raw_pages:
        for y0, y1, line in lines:
            in_margin = y0 < page_h * 0.10 or y1 > page_h * 0.90
            if _is_page_noise(line):
                continue
            if in_margin and _normalize_for_hf(line) in repeated_hf:
                continue
            clean_stream.append((line, page_no))

    # 3. 缝合 PDF 硬换行（包括跨页断句），保留段落起始 page_no
    merged: list[tuple[str, int]] = []
    for line, page_no in clean_stream:
        is_structural = (
            _legal_heading_info(line) is not None
            or bool(MD_HEADING_RE.match(line))
            or bool(LIST_ITEM_RE.match(line))
        )
        if not merged or is_structural:
            merged.append((line, page_no))
            continue

        prev_text, prev_page = merged[-1]
        prev_heading = _legal_heading_info(prev_text)
        # 上一行是纯编/章/节标题，或已以句末标点结尾 -> 另起一段
        prev_is_pure_header = (
            (prev_heading is not None and prev_heading[0] <= 3)
            or bool(MD_HEADING_RE.match(prev_text))
        )
        if prev_is_pure_header or _END_PUNCT_RE.search(prev_text):
            merged.append((line, page_no))
        else:
            # 中文直接拼接，英文之间补一个空格
            sep = " " if (prev_text[-1].isascii() and line[0].isascii()) else ""
            merged[-1] = (f"{prev_text}{sep}{line}", prev_page)

    # 4. 构建带完整层级路径的语义块列表
    return _build_blocks_from_paragraphs(merged)


def _docx_table_to_markdown(table: Table) -> str:
    """将 Word 表格转为标准 Markdown 表格，避免字段关系丢失。"""
    rows_text: list[list[str]] = []
    for row in table.rows:
        cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
        if any(cells):
            rows_text.append(cells)
    if not rows_text:
        return ""
    col_count = max(len(r) for r in rows_text)
    padded = [r + [""] * (col_count - len(r)) for r in rows_text]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def parse_docx(path: Path) -> list[dict]:
    """按原文顺序提取 DOCX 段落与表格，并维护标题层级路径。"""
    doc = DocxDocument(str(path))
    blocks: list[dict] = []
    stack: dict[int, str] = {}

    for child in doc.element.body.iterchildren():
        tag = child.tag
        if tag.endswith("}p"):
            para = Paragraph(child, doc)
            text = re.sub(r"\s+", " ", para.text).strip()
            if not text:
                continue

            style_name = (para.style.name or "").strip() if para.style else ""
            hm = WORD_HEADING_RE.match(style_name)
            if hm:
                raw_lvl = int(hm.group(1)) if hm.group(1) else 2
                lvl = max(0, raw_lvl - 1)  # Heading 1 -> 0, Heading 2 -> 1 ...
                sec_path = _update_stack(stack, lvl, text)
                blocks.append({
                    "kind": "heading",
                    "level": lvl,
                    "is_unit_start": lvl >= 2 or bool(ARTICLE_RE.match(text)),
                    "section_path": sec_path,
                    "page": None,
                    "text": text,
                })
                continue

            legal = _legal_heading_info(text)
            if legal is not None:
                lvl, title = legal
                sec_path = _update_stack(stack, lvl, title)
                blocks.append({
                    "kind": "article" if lvl == 4 else "heading",
                    "level": lvl,
                    "is_unit_start": lvl == 4,
                    "section_path": sec_path,
                    "page": None,
                    "text": text,
                })
                continue

            blocks.append({
                "kind": "paragraph",
                "level": 99,
                "is_unit_start": False,
                "section_path": _format_section_path(stack),
                "page": None,
                "text": text,
            })

        elif tag.endswith("}tbl"):
            md_table = _docx_table_to_markdown(Table(child, doc))
            if md_table:
                blocks.append({
                    "kind": "table",
                    "level": 99,
                    "is_unit_start": False,
                    "section_path": _format_section_path(stack),
                    "page": None,
                    "text": md_table,
                })

    return blocks


def parse_plain(path: Path) -> list[dict]:
    """解析 Markdown / TXT，保留标题栈，并将表格和围栏代码块识别为不可劈断的原子块。"""
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    return _parse_markdown_text(raw_text, page_no=None)


def _parse_markdown_text(text: str, page_no: int | None = None) -> list[dict]:
    blocks: list[dict] = []
    stack: dict[int, str] = {}
    lines = text.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i]
        line = raw.strip()

        # 空行与分隔线直接跳过
        if not line or MD_HR_RE.match(line):
            i += 1
            continue

        # 1. 围栏代码块（原子块）
        if line.startswith("```"):
            code_lines = [raw.rstrip()]
            i += 1
            while i < n:
                code_lines.append(lines[i].rstrip())
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append({
                "kind": "code",
                "level": 99,
                "is_unit_start": False,
                "section_path": _format_section_path(stack),
                "page": page_no,
                "text": "\n".join(code_lines).strip(),
            })
            continue

        # 2. Markdown 表格（原子块，不按单行拆散）
        if line.startswith("|") and line.endswith("|"):
            table_lines = [line]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if nxt.startswith("|") and nxt.endswith("|"):
                    table_lines.append(nxt)
                    i += 1
                else:
                    break
            blocks.append({
                "kind": "table",
                "level": 99,
                "is_unit_start": False,
                "section_path": _format_section_path(stack),
                "page": page_no,
                "text": "\n".join(table_lines),
            })
            continue

        # 3. Markdown 标题（# -> level 0，## -> level 1，### -> level 2 ...）
        if m := MD_HEADING_RE.match(line):
            lvl = len(m.group(1)) - 1
            title = m.group(2).strip()
            sec_path = _update_stack(stack, lvl, title)
            # ### 或带 "第X条" 的标题作为独立语义单元起点
            is_unit_start = lvl >= 2 or bool(ARTICLE_RE.match(title))
            blocks.append({
                "kind": "article" if is_unit_start else "heading",
                "level": lvl,
                "is_unit_start": is_unit_start,
                "section_path": sec_path,
                "page": page_no,
                "text": line,
            })
            i += 1
            continue

        # 4. 纯文本中的法律编/章/节/条（兼容 .txt 法规文件）
        if legal := _legal_heading_info(line):
            lvl, title = legal
            sec_path = _update_stack(stack, lvl, title)
            blocks.append({
                "kind": "article" if lvl == 4 else "heading",
                "level": lvl,
                "is_unit_start": lvl == 4,
                "section_path": sec_path,
                "page": page_no,
                "text": line,
            })
            i += 1
            continue

        # 5. 普通段落 / 引用 / 列表块（聚合到下一个空行或结构块前）
        para_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or MD_HR_RE.match(nxt)
                or nxt.startswith("```")
                or (nxt.startswith("|") and nxt.endswith("|"))
                or MD_HEADING_RE.match(nxt)
                or _legal_heading_info(nxt) is not None
            ):
                break
            para_lines.append(nxt)
            i += 1
        blocks.append({
            "kind": "paragraph",
            "level": 99,
            "is_unit_start": False,
            "section_path": _format_section_path(stack),
            "page": page_no,
            "text": "\n".join(para_lines),
        })

    return blocks


def _build_blocks_from_paragraphs(paragraphs: list[tuple[str, int]]) -> list[dict]:
    """将 PDF 缝合后的 (段落文本, 起始页码) 序列转化为带层级路径的块序列。"""
    blocks: list[dict] = []
    stack: dict[int, str] = {}

    for text, page_no in paragraphs:
        if m := MD_HEADING_RE.match(text):
            lvl = len(m.group(1)) - 1
            title = m.group(2).strip()
            sec_path = _update_stack(stack, lvl, title)
            is_unit_start = lvl >= 2 or bool(ARTICLE_RE.match(title))
            blocks.append({
                "kind": "article" if is_unit_start else "heading",
                "level": lvl,
                "is_unit_start": is_unit_start,
                "section_path": sec_path,
                "page": page_no,
                "text": text,
            })
            continue

        if legal := _legal_heading_info(text):
            lvl, title = legal
            sec_path = _update_stack(stack, lvl, title)
            blocks.append({
                "kind": "article" if lvl == 4 else "heading",
                "level": lvl,
                "is_unit_start": lvl == 4,
                "section_path": sec_path,
                "page": page_no,
                "text": text,
            })
            continue

        blocks.append({
            "kind": "paragraph",
            "level": 99,
            "is_unit_start": False,
            "section_path": _format_section_path(stack),
            "page": page_no,
            "text": text,
        })

    return blocks


def parse(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix == ".docx":
        return parse_docx(path)
    if suffix in (".md", ".txt", ".markdown"):
        return parse_plain(path)
    raise ValueError(f"暂不支持的文件类型：{suffix}")


# ---------------------------------------------------------------
# 语义优先 + 递归兜底分块器（保护表格 & 精准维护页码/路径）
# ---------------------------------------------------------------
def _split_markdown_table(table_text: str, max_len: int) -> list[str]:
    """若单张 Markdown 表格超长，按行切分并在每个子表顶部自动补全表头。"""
    lines = table_text.splitlines()
    if len(lines) <= 3 or len(table_text) <= max_len:
        return [table_text]

    header = lines[:2]
    header_str = "\n".join(header)
    parts: list[str] = []
    cur_rows = list(header)
    cur_len = len(header_str)

    for row in lines[2:]:
        if cur_len + len(row) + 1 > max_len and len(cur_rows) > 2:
            parts.append("\n".join(cur_rows))
            cur_rows = list(header)
            cur_len = len(header_str)
        cur_rows.append(row)
        cur_len += len(row) + 1

    if len(cur_rows) > 2:
        parts.append("\n".join(cur_rows))
    return parts or [table_text]


def _recursive_split_text(text: str, max_len: int, overlap: int) -> list[str]:
    """对超长段落按 换行 -> 句末标点 -> 定长窗口 逐级递归切分。"""
    if len(text) <= max_len:
        return [text]

    # 1. 优先按内部换行切
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1:
        return _pack_pieces(lines, sep="\n", max_len=max_len, overlap=overlap)

    # 2. 按中英文句末标点切
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        return _pack_pieces(sentences, sep="", max_len=max_len, overlap=overlap)

    # 3. 极端无标点长串，按定长窗口兜底切
    step = max(1, max_len - overlap)
    return [text[i : i + max_len] for i in range(0, len(text), step)]


def _pack_pieces(pieces: list[str], sep: str, max_len: int, overlap: int) -> list[str]:
    """将细粒度片段打包为 <= max_len 的子块，块间保留 overlap 字符重叠。"""
    # 若单个片段本身仍超长，继续向下递归拆解
    normalized: list[str] = []
    for p in pieces:
        if len(p) > max_len:
            step = max(1, max_len - overlap)
            normalized.extend(p[i : i + max_len] for i in range(0, len(p), step))
        else:
            normalized.append(p)

    result: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for piece in normalized:
        add_len = len(piece) + (len(sep) if buf else 0)
        if buf and buf_len + add_len > max_len:
            chunk_text = sep.join(buf).strip()
            result.append(chunk_text)
            tail = chunk_text[-overlap:].strip() if overlap > 0 else ""
            if tail and len(tail) + len(piece) + len(sep) <= max_len:
                buf = [tail, piece]
                buf_len = len(tail) + len(sep) + len(piece)
            else:
                buf = [piece]
                buf_len = len(piece)
        else:
            buf.append(piece)
            buf_len += add_len

    if buf:
        result.append(sep.join(buf).strip())
    return result


def chunk_blocks(
    blocks: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """两阶段分块：
    Stage 1: 按语义边界（第X条 / ###小节 / 章切换）聚合成完整语义单元，不生成孤立空标题块。
    Stage 2: 单元 <= 800 字整条输出；> 800 字按段落/表行/句子递归切分，块首注入完整章节路径。
    """
    # Stage 1: 聚合语义单元
    units: list[dict] = []
    cur_unit: dict | None = None

    def close_unit() -> None:
        nonlocal cur_unit
        if cur_unit and cur_unit["elements"]:
            units.append(cur_unit)
        cur_unit = None

    for blk in blocks:
        kind = blk["kind"]
        sec_path = blk["section_path"]

        # 纯上位章/节标题（如 "## 第二章 预警分级"）只更新路径，不单独生成空壳块
        if kind == "heading" and not blk["is_unit_start"]:
            close_unit()
            continue

        # 遇到新条款 / 新小节，开启新的语义单元
        if blk["is_unit_start"]:
            close_unit()
            cur_unit = {
                "section_path": sec_path,
                "page_no": blk["page"],
                "elements": [blk],
            }
            continue

        # 正文、表格、代码块归属当前语义单元（若前面没有条款头，如文首说明/序言，则自动建单元）
        if cur_unit is None:
            cur_unit = {
                "section_path": sec_path,
                "page_no": blk["page"],
                "elements": [blk],
            }
        else:
            # 防止上位章节已切换却误挂到上一章的尾块上
            if sec_path and cur_unit["section_path"] and sec_path != cur_unit["section_path"]:
                close_unit()
                cur_unit = {
                    "section_path": sec_path,
                    "page_no": blk["page"],
                    "elements": [blk],
                }
            else:
                cur_unit["elements"].append(blk)

    close_unit()

    # Stage 2: 单元级输出或递归切分
    chunks: list[dict] = []
    for unit in units:
        sec_path = unit["section_path"]
        prefix = f"【{sec_path}】\n" if sec_path else ""
        max_body = max(200, chunk_size - len(prefix))

        full_body = "\n\n".join(el["text"] for el in unit["elements"]).strip()
        if not full_body:
            continue

        # 绝大多数条款 <= 800 字：整条无损成块
        if len(full_body) <= max_body:
            chunks.append({
                "content": f"{prefix}{full_body}",
                "page_no": unit["page_no"],
                "section_path": sec_path,
            })
            continue

        # 超长条款（> 800 字）：展开超长元素（表格保留表头，段落按句递归），再打包加 100 字重叠
        atomic_items: list[tuple[str, int | None, str]] = []
        for el in unit["elements"]:
            el_text, el_page, el_kind = el["text"], el["page"], el["kind"]
            if len(el_text) <= max_body:
                atomic_items.append((el_text, el_page, el_kind))
            elif el_kind == "table":
                for sub_tbl in _split_markdown_table(el_text, max_body):
                    atomic_items.append((sub_tbl, el_page, "table"))
            else:
                for sub_txt in _recursive_split_text(el_text, max_body, chunk_overlap):
                    atomic_items.append((sub_txt, el_page, el_kind))

        sub_buf: list[str] = []
        sub_len = 0
        sub_page: int | None = None
        has_real_content = False  # 独立标记，彻底防止 overlap 尾巴锁死 page_no

        def flush_sub() -> str:
            nonlocal sub_buf, sub_len, sub_page, has_real_content
            body = "\n\n".join(sub_buf).strip()
            if body:
                chunks.append({
                    "content": f"{prefix}{body}",
                    "page_no": sub_page if sub_page is not None else unit["page_no"],
                    "section_path": sec_path,
                })
            sub_buf = []
            sub_len = 0
            sub_page = None
            has_real_content = False
            return body

        for item_text, item_page, item_kind in atomic_items:
            sep_len = 2 if sub_buf else 0
            if has_real_content and sub_len + sep_len + len(item_text) > max_body:
                prev_body = flush_sub()
                # 若下一块是带表头的独立表格，不拼文本尾巴以免破坏表格结构
                if item_kind != "table" and chunk_overlap > 0 and prev_body:
                    tail = prev_body[-chunk_overlap:].strip()
                    if tail and len(tail) + len(item_text) + 2 <= max_body:
                        sub_buf.append(tail)
                        sub_len = len(tail)

            if not has_real_content:
                sub_page = item_page
                has_real_content = True

            sub_buf.append(item_text)
            sub_len += (2 if len(sub_buf) > 1 else 0) + len(item_text)

        if has_real_content:
            flush_sub()

    return chunks



# --------------------------------------------------------------
# 入库流程
# --------------------------------------------------------------
async def ingest_file(path: Path, title: str | None = None) -> dict:
    """ 幂等单事务入库：
    1. 仅跳过 status='ready' 的相同 sha256 文件；历史 failed 记录允许自动重试覆盖
    2. 在事务外完成解析、分块与全部批量 embedding，避免长事务占用连接
    3. 在单个数据库事务内原子写入 documents 与全部 chunks（含 content_tsv），失败自动全回滚
    """
    raw = path.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()
    title = title or path.stem
    source_type = path.suffix.lstrip(".").lower()

    # 1. 真幂等检查：只有已 ready 的同哈希文件才跳过
    async with pool().acquire() as conn:
        existed = await conn.fetchrow(
            "SELECT id, status FROM documents WHERE file_hash = $1", file_hash
        )
        if existed and existed["status"] == "ready":
            return {
                "doc_id": existed["id"],
                "skipped": True,
                "reason": "文件已存在（sha256 相同且状态为 ready）",
            }
        prev_doc_id: int | None = existed["id"] if existed else None

    # 2. 事务外完成解析、分块与批量向量化
    try:
        blocks = parse(path)
        chunks = chunk_blocks(blocks)
        if not chunks:
            raise ValueError("解析后没有提取到文本，可能是扫描件（需要 OCR）")

        all_vectors: list[list[float]] = []
        batch_size = 16
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c["content"][:MAX_CHARS_PER_REQUEST] for c in batch]
            vectors = await embed_with_ollama(texts)
            if len(vectors) != len(batch):
                raise ValueError(
                    f"embedding 数量不匹配：期望 {len(batch)}，实际 {len(vectors)}"
                )
            all_vectors.extend(vectors)

        page_count = max((c["page_no"] or 0) for c in chunks) or None

        # 3. 单事务原子写入 documents + 全部 chunks + content_tsv
        async with pool().acquire() as conn:
            async with conn.transaction():
                if prev_doc_id is not None:
                    doc_id = prev_doc_id
                    await conn.execute("DELETE FROM chunks WHERE doc_id = $1", doc_id)
                    await conn.execute(
                        """UPDATE documents
                           SET title = $1, source_type = $2, file_path = $3,
                               file_size = $4, page_count = $5, chunk_count = $6,
                               status = 'ready', error_msg = NULL, updated_at = now()
                           WHERE id = $7""",
                        title, source_type, str(path), len(raw),
                        page_count, len(chunks), doc_id,
                    )
                else:
                    doc_id = await conn.fetchval(
                        """INSERT INTO documents
                               (title, source_type, file_path, file_hash,
                                file_size, page_count, chunk_count, status)
                           VALUES ($1, $2, $3, $4, $5, $6, $7, 'ready')
                           RETURNING id""",
                        title, source_type, str(path), file_hash,
                        len(raw), page_count, len(chunks),
                    )

                rows = [
                    (
                        doc_id,
                        seq,
                        c["content"],
                        to_bigram(c["content"]),
                        str(all_vectors[seq]),
                        c["page_no"],
                        c["section_path"],
                        len(c["content"]),
                    )
                    for seq, c in enumerate(chunks)
                ]
                await conn.executemany(
                    """INSERT INTO chunks
                           (doc_id, seq, content, content_bigram, content_tsv,
                            embedding, page_no, section_path, token_count)
                       VALUES ($1, $2, $3, $4, to_tsvector('simple', $4),
                               $5::vector, $6, $7, $8)""",
                    rows,
                )

        return {"doc_id": doc_id, "chunks": len(chunks), "title": title}

    except Exception as exc:
        # 失败隔离：仅记录文档失败状态，不残留任何半截 chunks
        err = str(exc)[:500]
        async with pool().acquire() as conn:
            if prev_doc_id is not None:
                await conn.execute(
                    """UPDATE documents
                       SET status = 'failed', error_msg = $1, updated_at = now()
                       WHERE id = $2""",
                    err, prev_doc_id,
                )
            else:
                await conn.execute(
                    """INSERT INTO documents
                           (title, source_type, file_path, file_hash,
                            file_size, status, error_msg)
                       VALUES ($1, $2, $3, $4, $5, 'failed', $6)""",
                    title, source_type, str(path), file_hash, len(raw), err,
                )
        raise


_IGNORED_DOC_STEMS = {"readme", "知识库清单与准备指南"}


def _should_skip_file(path: Path) -> bool:
    """批量扫描目录时跳过隐藏文件及开发说明/指南类非业务文档，避免污染知识库与拒答评测。"""
    if not path.is_file() or path.name.startswith("."):
        return True
    stem_lower = path.stem.lower()
    if stem_lower in _IGNORED_DOC_STEMS or "准备指南" in path.stem:
        return True
    return False


async def ingest_dir(dir_path: Path) -> list[dict]:
    """扫描目录，按文件类型解析入库（自动跳过 README/准备指南等非业务说明文件）。"""
    results = []
    for path in sorted(dir_path.iterdir()):
        if _should_skip_file(path):
            print(f"- 跳过说明/非业务文件: {path.name}")
            continue
        if path.suffix.lower() not in (".pdf", ".docx", ".md", ".txt", ".markdown"):
            continue
        try:
            results.append(await ingest_file(path))
            print(f"✓ {path.name}")
        except Exception as exc:
            print(f"✗ {path.name}: {exc}")
            results.append({"file": path.name, "error": str(exc)})
    return results

def preview_file(path: Path, limit: int = 5) -> None:
    """本地验收工具：不依赖数据库，直接查看解析与分块结果。"""
    blocks = parse(path)
    chunks = chunk_blocks(blocks)
    print(f"文件: {path.name} | 原始块: {len(blocks)} | 最终 chunk 数: {len(chunks)}")
    print("=" * 72)
    for seq, c in enumerate(chunks[:limit]):
        print(
            f"[seq={seq}] page_no={c['page_no']} | section={c['section_path']!r} "
            f"| len={len(c['content'])}"
        )
        print(c["content"])
        print("-" * 72)


async def _cli_ingest(target: Path) -> None:
    """命令行入库入口：显式初始化并在退出时释放连接池。"""
    await init_pool()
    try:
        if target.is_file():
            print(await ingest_file(target))
        else:
            print(await ingest_dir(target))
    finally:
        await close_pool()


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "--preview":
        limit = int(sys.argv[3]) if len(sys.argv) >= 4 else 5
        preview_file(Path(sys.argv[2]), limit=limit)
    else:
        target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("knowledge_base")
        asyncio.run(_cli_ingest(target))