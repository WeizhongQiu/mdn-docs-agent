"""Export a directory of MDN Markdown pages as UTF-8 JSONL chunks."""

import argparse
import json
import re
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import NAMESPACE_DNS, uuid5

import yaml
from langchain_text_splitters import (
    ExperimentalMarkdownSyntaxTextSplitter,
    RecursiveCharacterTextSplitter,
)

from config import CHUNKS_DIR, CORPUS_PATH, JSONL_PATH, RAW_ROOT


PROJECT_NAMESPACE = uuid5(NAMESPACE_DNS, "mdn-docs-agent")
FRONT_MATTER_END = re.compile(r"^---[ \t]*(?:\n|$)", re.MULTILINE)
MARKDOWN_HEADERS = [("##", "h2"), ("###", "h3"), ("####", "h4")]
PROSE_SEPARATORS = [r"\n[ \t]*\n", r"[。！？!?；;]|\.(?=\s)", r"\n", r"[ \t]+", ""]


class MDNMarkdownSplitter(ExperimentalMarkdownSyntaxTextSplitter):
    """Preserve MDN's indented fences and examples with nested fence markers."""

    def _match_header(self, line: str) -> re.Match[str] | None:
        match = re.match(r"^ {0,3}(#{1,6})[ \t]+([^\n]+)", line)
        if match and match[1] in self.splittable_headers:
            return match
        return None

    @staticmethod
    def _match_code(line: str) -> re.Match[str] | None:
        return re.match(r"^ {0,3}(?:`{3,}|~{3,})([^\n]*)", line)

    def _resolve_code_chunk(self, current_line: str, raw_lines: list[str]) -> str:
        opening = self._match_code(current_line)
        assert opening is not None
        marker = current_line[:opening.start(1)].lstrip()
        for end, line in enumerate(raw_lines, start=1):
            closing = self._match_code(line)
            if closing and line.lstrip().startswith(marker) and not closing[1].strip():
                break
        else:
            end = len(raw_lines)

        text = current_line + "".join(raw_lines[:end])
        del raw_lines[:end]
        return text

    @staticmethod
    def _match_horz(line: str) -> None:
        # Keep horizontal rules in the Markdown content.
        return None


def read_page(path: Path) -> tuple[str | None, str]:
    text = path.read_text(encoding="utf-8-sig")
    first_line, _, remainder = text.partition("\n")
    if first_line.rstrip() != "---":
        return None, text

    end = FRONT_MATTER_END.search(remainder)
    if end is None:
        raise ValueError(f"Unclosed front matter in {path}")

    try:
        # Preserve titles that YAML would otherwise interpret as numbers or booleans.
        metadata = yaml.load(remainder[:end.start()], Loader=yaml.BaseLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid front matter in {path}: {error}") from error
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"Expected a front matter mapping in {path}")
    title = metadata.get("title") if metadata else None
    return (title if isinstance(title, str) else None), remainder[end.end():]


def split_code(text: str, size: int) -> Iterator[str]:
    lines = text.splitlines(keepends=True)
    if len(lines) < 4:
        yield text
        return

    # Keep the opening and closing fence with an adjacent line of code.
    lines[1] = lines[0] + lines[1]
    lines[-2] += lines[-1]
    pending = ""
    for line in lines[1:-1]:
        if pending and len(pending) + len(line) > size:
            yield pending
            pending = ""
        pending += line
    yield pending


def page_chunks(
    body: str,
    markdown_splitter: ExperimentalMarkdownSyntaxTextSplitter,
    prose_splitter: RecursiveCharacterTextSplitter,
    chunk_size: int,
) -> Iterator[tuple[list[str], str]]:
    for section in markdown_splitter.split_text(body):
        headings = [
            re.sub(r"[ \t]+#+[ \t]*$", "", section.metadata[key]).strip()
            for _, key in MARKDOWN_HEADERS
            if key in section.metadata
        ]
        text = section.page_content.strip("\n")
        if len(text) <= chunk_size:
            yield headings, text
        elif "Code" in section.metadata:
            for part in split_code(text, chunk_size):
                yield headings, part
        else:
            for part in prose_splitter.split_text(text):
                yield headings, part


def raise_walk_error(error: OSError) -> None:
    raise error


def mdn_pages(input_dir: Path) -> Iterator[Path]:
    for directory, subdirs, filenames in input_dir.walk(on_error=raise_walk_error):
        subdirs.sort()
        page = directory / "index.md"
        if page.name in filenames and not page.is_symlink():
            yield page


def export_chunks(
    pages: Iterator[Path],
    source_root: Path | None,
    output: Path,
    chunk_size: int,
    overlap: int,
) -> tuple[int, int]:
    markdown_splitter = MDNMarkdownSplitter(
        headers_to_split_on=MARKDOWN_HEADERS)
    prose_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=PROSE_SEPARATORS,
        is_separator_regex=True,
        keep_separator="end",
        strip_whitespace=False,
    )
    page_count = chunk_count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            for page in pages:
                title, body = read_page(page)
                try:
                    id_path = page.relative_to(
                        RAW_ROOT, walk_up=True).as_posix()
                except ValueError:
                    # A path on another drive has no relative path to RAW_ROOT.
                    id_path = page.as_posix()
                source_path = page.relative_to(
                    source_root).as_posix() if source_root else id_path
                chunk_index = 0
                for headings, text in page_chunks(body, markdown_splitter, prose_splitter, chunk_size):
                    if not text.strip():
                        continue
                    record = {
                        "chunk_id": str(uuid5(PROJECT_NAMESPACE, f"{id_path}#{chunk_index}")),
                        "source_path": source_path,
                        "title": title or page.parent.name,
                        "heading_path": headings,
                        "chunk_index": chunk_index,
                        "text": text.strip("\n"),
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    chunk_index += 1
                page_count += 1
                chunk_count += chunk_index
        if not page_count:
            raise ValueError(
                "No index.md files found in the selected directory")
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return page_count, chunk_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        help="Directory to scan recursively (default: CORPUS in config.py)")
    parser.add_argument("--output", type=Path,
                        help="Destination JSONL file (default: data/chunks/<input-name>.chunks.jsonl)")
    parser.add_argument("--source-root", type=Path,
                        help="Base directory for the source_path field")
    parser.add_argument("--chunk-size", type=int, default=1200,
                        help="Target chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int,
                        default=120, help="Overlap for split prose")
    parser.add_argument("--max-files", type=int,
                        help="Maximum number of pages to read")
    args = parser.parse_args()

    input_dir = CORPUS_PATH
    output = JSONL_PATH
    if args.input is not None:
        input_dir = args.input.resolve()
        if not input_dir.is_dir() and not args.input.is_absolute():
            input_dir = (RAW_ROOT / args.input).resolve()
        if input_dir.is_relative_to(RAW_ROOT):
            name = "-".join(input_dir.relative_to(RAW_ROOT).parts) or RAW_ROOT.name
        else:
            name = input_dir.name or "root"
        output = CHUNKS_DIR / f"{name}.chunks.jsonl"
    if not input_dir.is_dir():
        parser.error(f"Input directory does not exist: {input_dir}")
    if args.output is not None:
        output = args.output
    source_root = args.source_root.resolve() if args.source_root else None
    if source_root is not None and not input_dir.is_relative_to(source_root):
        parser.error("--input must be inside --source-root")
    if not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("Require 0 <= --chunk-overlap < --chunk-size")
    if args.max_files is not None and args.max_files < 1:
        parser.error("--max-files must be positive")
    if output.name == "index.md":
        parser.error(
            "Choose a JSONL output path to avoid replacing an MDN page")

    try:
        page_count, chunk_count = export_chunks(
            islice(mdn_pages(input_dir), args.max_files),
            source_root,
            output,
            args.chunk_size,
            args.chunk_overlap,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(
        f"Exported {chunk_count} chunks from {page_count} pages to {output}")


if __name__ == "__main__":
    main()
