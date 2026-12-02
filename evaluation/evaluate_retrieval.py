"""Chạy Top-3 trên 15 câu hỏi StudyRAG; mặc định sinh câu trả lời bằng Gemini.

Từ thư mục gốc dự án:
  python evaluation/evaluate_retrieval.py
  python evaluation/evaluate_retrieval.py --strategy fixed
  python evaluation/evaluate_retrieval.py --strategy both

Nhãn trong Excel là TRANG PDF, không phải chunk_id. Các tỷ lệ xuất ra là
page-level proxy, KHÔNG phải Precision@3/Recall@3 chuẩn ở mức chunk.
Ghi thêm câu trả lời và trạng thái kiểm chứng; answered không đồng nghĩa trả lời đúng.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS = {"x": MAIN_NS}


def _xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Đọc sheet đầu tiên của XLSX bằng thư viện chuẩn, không cần openpyxl."""
    with zipfile.ZipFile(path) as zf:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            shared = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for item in shared.findall("x:si", NS):
                strings.append("".join(n.text or "" for n in item.findall(".//x:t", NS)))

        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        for element in sheet.findall(".//x:sheetData/x:row", NS):
            record: dict[str, str] = {}
            for cell in element.findall("x:c", NS):
                ref = cell.attrib.get("r", "")
                col = re.match(r"[A-Z]+", ref)
                if not col:
                    continue
                inline = cell.find("x:is", NS)
                value = cell.find("x:v", NS)
                if inline is not None:
                    content = "".join(n.text or "" for n in inline.findall(".//x:t", NS))
                elif value is not None:
                    content = value.text or ""
                    if cell.attrib.get("t") == "s":
                        content = strings[int(content)]
                else:
                    content = ""
                record[col.group()] = content.strip()
            if record.get("A", "").startswith("Q") and record.get("C"):
                rows.append(record)
    if not rows:
        raise ValueError("Không thấy các câu hỏi Q01...Q15 trong sheet đầu của Excel.")
    return rows


def _pages(value: str) -> set[int]:
    """Nhãn trang dạng '5|11' hoặc '7-10'."""
    result: set[int] = set()
    for section in re.split(r"[|,;]", value):
        section = section.strip()
        matched = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", section)
        if matched:
            first, last = map(int, matched.groups())
            if last < first or last - first > 1000:
                raise ValueError(f"Dải trang không hợp lệ: {section}")
            result.update(range(first, last + 1))
        elif section.isdecimal():
            result.add(int(section))
    return result


def _select_pdf(folder: Path, supplied: Path | None, expected_name: str = "") -> Path:
    if supplied is not None:
        if not supplied.is_absolute() and not supplied.is_file():
            supplied = PROJECT_ROOT / supplied
        if not supplied.is_file():
            raise FileNotFoundError(
                f"Không thấy PDF: {supplied}\n"
                "Dùng lệnh PowerShell: Get-ChildItem .\\sample -File | Select-Object Name"
            )
        return supplied

    search_folders = [
        folder,
        PROJECT_ROOT / "data" / "sample",
        PROJECT_ROOT / "data" / "pdfs",
        PROJECT_ROOT / "data" / "raw",
    ]
    files: list[Path] = []
    for base in search_folders:
        if base.is_dir():
            files.extend(p for p in base.rglob("*") if p.is_file() and p.suffix.casefold() == ".pdf")
    files = sorted(set(files))

    # Nếu file Excel chứa tên PDF, dùng tên đó trước.
    expected = expected_name.casefold().strip()
    exact_matches = [p for p in files if expected and p.name.casefold() == expected]
    if len(exact_matches) == 1:
        return exact_matches[0]
    matches = [p for p in files if "mmt" in p.name.casefold()]
    if len(matches) == 1:
        return matches[0]
    if len(files) == 1:
        print(f"Chỉ phát hiện một PDF: {files[0].name}; sử dụng file này.")
        return files[0]
    file_list = "\n".join(f"  - {p.relative_to(PROJECT_ROOT)}" for p in files) or "  (không tìm thấy PDF)"
    raise FileNotFoundError(
        "Không xác định duy nhất PDF MMT. Các PDF đã tìm thấy:\n"
        f"{file_list}\n"
        "Kiểm tra tên file bằng: Get-ChildItem .\\sample -File | Select-Object Name\n"
        "Sau đó chạy: python evaluation/evaluate_retrieval.py --strategy recursive "
        '--pdf "sample/TEN_FILE_CHINH_XAC.pdf"'
    )


def _save_results(output_dir: Path, strategy: str, top_rows: list[dict],
                  summary_rows: list[dict]) -> None:
    """Checkpoint after every question; an interrupted run keeps completed rows."""
    for label, rows in (("top3", top_rows), ("summary", summary_rows)):
        if not rows:
            continue
        path = output_dir / f"{strategy}_{label}.csv"
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Xem Top-3 retrieval cho 15 câu hỏi MMT")
    parser.add_argument("--strategy", choices=["fixed", "recursive", "both"], default="both")
    parser.add_argument("--pdf", type=Path, help="Đường dẫn PDF; mặc định chọn PDF có MMT trong sample/")
    parser.add_argument("--questions", type=Path,
                        default=PROJECT_ROOT / "evaluation" / "StudyRAG_15_cau_danh_gia_MMT.xlsx")
    parser.add_argument("--size", type=int, default=750)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "evaluation" / "results")
    parser.add_argument("--question-ids", nargs='+', help="Chỉ chạy các ID chỉ định, ví dụ Q05 Q06")
    args = parser.parse_args()

    from studyrag.pipeline import StudyRAG
    from studyrag.generation import GeminiGenerator, GenerationError, build_context
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / '.env')
    generator = GeminiGenerator()

    questions = _xlsx_rows(args.questions)
    pdf_path = _select_pdf(PROJECT_ROOT / "sample", args.pdf, questions[0].get("G", ""))
    if len(questions) != 15:
        print(f"Cảnh báo: File Excel có {len(questions)} câu, đề yêu cầu 15 câu.")
    if args.question_ids:
        selected = set(args.question_ids)
        unknown = selected - {row['A'] for row in questions}
        if unknown:
            parser.error('Không tìm thấy ID: ' + ', '.join(sorted(unknown)))
        questions = [row for row in questions if row['A'] in selected]

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    strategies = ["fixed", "recursive"] if args.strategy == "both" else [args.strategy]
    pdf_data = pdf_path.read_bytes()
    for strategy in strategies:
        print(f"\n=== {strategy.upper()} ===")
        print("Đang nạp PDF, tạo/mở index... Lần đầu có thể mất vài phút.")
        start = time.perf_counter()
        rag = StudyRAG.from_files([(pdf_path.name, pdf_data)], strategy, args.size, args.overlap)
        print(f"{len(rag.pages)} trang | {len(rag.chunks)} chunks | {time.perf_counter()-start:.1f}s chuẩn bị")

        top_rows = []
        summary_rows = []
        for row in questions:
            qid, group, question = row["A"], row.get("B", ""), row["C"]
            relevant_pages = _pages(row.get("D", ""))
            tic = time.perf_counter()
            hits = rag.searcher.search(question, top_k=3, candidate_k=min(16, len(rag.chunks)))
            latency_ms = (time.perf_counter() - tic) * 1000
            answer_start = time.perf_counter()
            error_code, error_message = '', ''
            try:
                generated = generator.generate(question, build_context(hits))
                answer = generated['answer']
                answer_status = generated['status']
                cited_pages = {item['page'] for item in generated['sources']}
            except GenerationError as error:
                # Keep retrieval metrics and distinguish an API/output failure from abstention.
                answer, answer_status, cited_pages = '', 'generation_error', set()
                error_code, error_message = error.code, str(error)
            answer_latency_ms = (time.perf_counter() - answer_start) * 1000
            found_pages = {h.chunk.page for h in hits}
            correct_hits = sum(h.chunk.page in relevant_pages for h in hits)
            page_precision_proxy = correct_hits / 3
            page_recall_proxy = len(found_pages & relevant_pages) / len(relevant_pages) if relevant_pages else 0.0
            summary_rows.append({
                "id": qid, "group": group, "question": question,
                "ground_truth_pages": "|".join(map(str, sorted(relevant_pages))),
                "retrieved_pages": "|".join(str(h.chunk.page) for h in hits),
                "page_hit_at_3": int(bool(found_pages & relevant_pages)),
                "page_precision_proxy_at_3": round(page_precision_proxy, 4),
                "page_recall_proxy_at_3": round(page_recall_proxy, 4),
                "latency_ms": round(latency_ms, 1),
                "answer_mode": "gemini",
                "answer_status": answer_status,
                "error_code": error_code,
                "error_message": error_message,
                "cited_pages": "|".join(map(str, sorted(cited_pages))),
                "answer": answer,
                "answer_latency_ms": round(answer_latency_ms, 1),
            })
            print(f"\n{qid} {question}\n  Nhãn trang: {sorted(relevant_pages)}")
            print(f"  Trả lời: {answer_status}")
            if error_code:
                print(f"  Lỗi [{error_code}]: {error_message}")
            for rank, hit in enumerate(hits, 1):
                status = "ĐÚNG TRANG" if hit.chunk.page in relevant_pages else "KHÁC TRANG"
                print(f"  #{rank} | PDF trang {hit.chunk.page} | {status} | {hit.chunk.chunk_id}")
                top_rows.append({
                    "id": qid, "group": group, "question": question, "rank": rank,
                    "chunk_id": hit.chunk.chunk_id, "source": hit.chunk.source,
                    "page": hit.chunk.page, "score": round(hit.score, 6),
                    "matches_ground_truth_page": int(hit.chunk.page in relevant_pages),
                    "text": hit.chunk.text,
                })
            _save_results(output_dir, strategy, top_rows, summary_rows)

        for label in ('top3', 'summary'):
            path = output_dir / f"{strategy}_{label}.csv"
            display_path = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
            print(f"\nĐã xuất: {display_path}")

        count = len(summary_rows)
        print(f"Page Hit@3: {sum(r['page_hit_at_3'] for r in summary_rows)/count:.1%}")
        print(f"Page Precision proxy@3: {sum(r['page_precision_proxy_at_3'] for r in summary_rows)/count:.1%}")
        print(f"Page Recall proxy@3: {sum(r['page_recall_proxy_at_3'] for r in summary_rows)/count:.1%}")
        answered = sum(row['answer_status'] == 'answered' for row in summary_rows)
        print(f"Có câu trả lời: {answered}/{count} (chưa chấm độ đúng/đủ; xem cột answer)")
        failed = sum(row['answer_status'] == 'generation_error' for row in summary_rows)
        print(f"Lỗi sinh câu trả lời: {failed}/{count}; xem error_code/error_message trong CSV.")
        print("LƯU Ý: Các chỉ số proxy chỉ dùng kiểm tra nhanh theo trang, không phải chunk-level Precision/Recall nghiệm thu.")


if __name__ == "__main__":
    main()
