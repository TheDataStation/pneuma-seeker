from dataclasses import dataclass, field

_EVIDENCE_CHARS = 240  # Keeps this many characters of a probe's result as evidence
ASKED_ENOUGH = 2  # Allows this many probes per information need


@dataclass
class InformationNeed:
    text: str
    evidence: list[str] = field(default_factory=list)
    reading: str | None = None

    def settled(self) -> bool:
        return bool(self.evidence and self.reading)


def _clean(text: str) -> str:
    return " ".join(text.split())


class InformationNeeds:
    """Keeps the chat's information needs by stable number, with what settled each."""

    def __init__(self, texts: list[str] | None = None) -> None:
        self.needs: dict[int, InformationNeed] = {
            i: InformationNeed(_clean(t)) for i, t in enumerate((t for t in texts or [] if t.strip()), 1)
        }

    def __bool__(self) -> bool:
        return bool(self.needs)

    def revise(self, changes: dict) -> str | None:
        """
        Applies {number: text (reworded, or added under a new number), or None (dropped)}; returns an error, or
        None. A reworded information need keeps its evidence and reading.
        """
        if not isinstance(changes, dict) or not changes:
            return "To change the information needs, pass {number: new text}, or {number: null} to remove one."
        for key, value in changes.items():
            if not str(key).isdigit() or (value is not None and not (isinstance(value, str) and value.strip())):
                return f"{key!r} must be a number mapped to a text, or to null to remove it."
        for key, value in changes.items():
            number = int(key)
            if value is None:
                self.needs.pop(number, None)
            elif number in self.needs:
                self.needs[number].text = _clean(value)
            else:
                self.needs[number] = InformationNeed(_clean(value))
        return None

    def record(self, results: list[dict]) -> list[int]:
        """
        Records probe results tagged with `need` (a number or a list) as evidence; returns the numbers. A probe
        that failed to run is no evidence, so it is not recorded.
        """
        recorded: list[int] = []
        for r in results:
            if r.get("failed"):
                continue
            tags = r.get("need")
            tags = tags if isinstance(tags, list) else [tags]
            answer = _clean(str(r.get("answer", "")))
            if len(answer) > _EVIDENCE_CHARS:
                answer = answer[:_EVIDENCE_CHARS] + "…"
            entry = answer + (" Data notes: " + " ".join(r["notes"]) if r.get("notes") else "")
            for tag in tags:
                if str(tag).isdigit() and int(tag) in self.needs:
                    self.needs[int(tag)].evidence.append(entry)
                    if int(tag) not in recorded:
                        recorded.append(int(tag))
        return recorded

    def set_readings(self, readings: dict) -> str | None:
        """Records {number: the reading adopted from its evidence}; a need without evidence takes none yet."""
        if not isinstance(readings, dict):
            return "readings must map information need numbers to what you conclude for each."
        for key, value in readings.items():
            need = self.needs.get(int(key)) if str(key).isdigit() else None
            if need is None or not (isinstance(value, str) and value.strip()):
                return f"readings: {key!r} must be the number of a current information need, mapped to a reading."
            if not need.evidence:
                return f"Information need {key} has no evidence yet. Probe it first (probe with information_need {key})."
        for key, value in readings.items():
            self.needs[int(key)].reading = value.strip()
        return None

    def unsettled(self) -> list[int]:
        return [i for i, n in self.needs.items() if not n.settled()]

    def render(self) -> str:
        """Returns the list for the agent: each information need with its evidence and reading, or what it lacks."""
        lines = []
        for i, n in self.needs.items():
            lines.append(f"{i}. {n.text}")
            lines += [f"   evidence: {e}" for e in n.evidence[-2:]]
            if n.reading:
                lines.append(f"   reading: {n.reading}")
            elif not n.evidence:
                lines.append(f"   no reading yet: probe it (probe with information_need {i})")
            elif len(n.evidence) >= ASKED_ENOUGH:
                lines.append(f"   probed {len(n.evidence)} times, the most allowed: state its reading (define_state with readings)")
            else:
                lines.append(f"   no reading yet: state its reading (define_state with readings)")
        return "\n".join(lines)
