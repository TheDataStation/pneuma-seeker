from pathlib import Path

ROOT = Path(__file__).parent


def skill(role: str) -> str:
    """Returns a role's SKILL.md without its front matter."""
    text = (ROOT / role / "SKILL.md").read_text()
    if text.startswith("---"):
        text = text.split("---", 2)[2]
    return text.strip()
