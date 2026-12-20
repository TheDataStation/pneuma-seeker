from pneuma_seeker.session.state import Session

PAGE_CHARS = 30_000


def _page(output: int, text: str, offset: int) -> str:
    shown = text[offset:offset + PAGE_CHARS]
    end = offset + len(shown)
    if end >= len(text):
        return shown if offset == 0 else f"{shown}\n[Output {output}: characters {offset:,} to {end:,} of {len(text):,}. This is the end.]"
    return (f"{shown}\n[Output {output}: characters {offset:,} to {end:,} of {len(text):,}. To see more, call "
            f"read_result(output={output}, offset={end}).]")


def paged(session: Session, text: str) -> str:
    """Returns a tool reply as it is, or, when longer than a page, its first page (the whole is kept)."""
    if len(text) <= PAGE_CHARS:
        return text
    session.outputs.append(text)
    return _page(len(session.outputs), text, 0)


def read_result(session: Session, output: int, offset: int = 0) -> tuple[bool, str]:
    """Returns the page of a kept output that starts at `offset`."""
    if not (isinstance(output, int) and 1 <= output <= len(session.outputs)):
        return False, f"There is no output {output!r}. A reply that is too long to show at once gives its output number on its last line."
    text = session.outputs[output - 1]
    if not (isinstance(offset, int) and 0 <= offset < len(text)):
        return False, f"offset must be from 0 to {len(text) - 1:,} for output {output}."
    return True, _page(output, text, offset)
