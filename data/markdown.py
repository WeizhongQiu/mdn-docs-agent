"""Read the title and Markdown body of a local MDN page."""

import re
from pathlib import Path

import yaml


FRONT_MATTER_END = re.compile(r"^---[ \t]*(?:\n|$)", re.MULTILINE)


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
