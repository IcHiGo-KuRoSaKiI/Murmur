#!/usr/bin/env python3
"""Build Murmur's five preset character-level training corpora.

The four literary works are downloaded from Project Gutenberg, but all Gutenberg
headers, footers, license material, and trademark mentions are removed before the
files are redistributed. The code corpus emitted here is original and MIT-licensed.
"""

from __future__ import annotations

import json
import re
import textwrap
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "public" / "corpora"
BOOK_LIMIT = 250 * 1024
CODE_MIN = 60 * 1024
CODE_TARGET = 88 * 1024
CODE_MAX = 100 * 1024

BOOKS = (
    {
        "id": "sonnets",
        "title": "Shakespeare's Sonnets",
        "ebook": 1041,
        "file": "sonnets.txt",
    },
    {
        "id": "alice",
        "title": "Alice's Adventures in Wonderland",
        "ebook": 11,
        "file": "alice.txt",
    },
    {
        "id": "pride-prejudice",
        "title": "Pride and Prejudice",
        "ebook": 1342,
        "file": "pride-prejudice.txt",
    },
    {
        "id": "grimms",
        "title": "Grimms' Fairy Tales",
        "ebook": 2591,
        "file": "grimms.txt",
    },
)


def normalize(text: str) -> str:
    """Normalize Unicode and line endings without flattening meaningful layout."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text).strip() + "\n"


def cap_at_paragraph(text: str, byte_limit: int) -> str:
    """Cap UTF-8 text at the last complete paragraph within byte_limit."""
    encoded = text.encode("utf-8")
    if len(encoded) <= byte_limit:
        return text

    paragraphs = re.split(r"\n{2,}", text.strip())
    kept: list[str] = []
    used = 0
    for paragraph in paragraphs:
        addition = paragraph if not kept else "\n\n" + paragraph
        size = len(addition.encode("utf-8"))
        if used + size + 1 > byte_limit:
            break
        kept.append(paragraph)
        used += size
    if not kept:
        raise ValueError(f"No complete paragraph fits within {byte_limit} bytes")
    return "\n\n".join(kept).strip() + "\n"


def fetch_book(ebook: int) -> tuple[str, str]:
    url = f"https://www.gutenberg.org/cache/epub/{ebook}/pg{ebook}.txt"
    request = Request(url, headers={"User-Agent": "Murmur corpus builder/1.0"})
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8-sig"), url


def strip_gutenberg_wrapper(text: str) -> str:
    """Extract ebook content and remove every Project Gutenberg mention."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = re.search(
        r"(?im)^\*{3}\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*{3}\s*$",
        text,
    )
    end_matches = list(
        re.finditer(
            r"(?im)^\*{3}\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*{3}\s*$",
            text,
        )
    )
    if not start or not end_matches or end_matches[-1].start() <= start.end():
        raise ValueError("Could not locate Project Gutenberg content boundaries")
    body = text[start.end() : end_matches[-1].start()]

    # Defensive second pass: never redistribute a line carrying the trademark.
    body = "\n".join(
        line for line in body.split("\n") if "project gutenberg" not in line.casefold()
    )
    if "project gutenberg" in body.casefold():
        raise ValueError("Project Gutenberg mention survived sanitization")
    return normalize(body)


def drop_rare_characters(text: str, minimum: int = 5) -> tuple[str, dict[str, int]]:
    counts = Counter(text)
    dropped = {char: count for char, count in counts.items() if count < minimum}
    filtered = "".join(char for char in text if char not in dropped)
    return normalize(filtered), dropped


# The following generators author deterministic, original examples specifically for
# Murmur. They do not read or copy source code from this or any other repository.
DOMAINS = (
    ("Beacon", "signal", "strength"),
    ("Parcel", "shipment", "weight"),
    ("Garden", "plant", "moisture"),
    ("Orbit", "satellite", "altitude"),
    ("Library", "volume", "pages"),
    ("Harbor", "vessel", "draft"),
    ("Kitchen", "recipe", "minutes"),
    ("Studio", "track", "duration"),
    ("Market", "order", "quantity"),
    ("Weather", "reading", "temperature"),
    ("Workshop", "tool", "condition"),
    ("Trail", "waypoint", "distance"),
)


def ts_registry(name: str, item: str, metric: str) -> str:
    lower = name.lower()
    return f'''// {name}: immutable records, validation, and a tiny in-memory index.
type {name}Id = string & {{ readonly __brand: "{name}Id" }};

interface {name}Record {{
  readonly id: {name}Id;
  readonly label: string;
  readonly {metric}: number;
  readonly tags: readonly string[];
}}

function parse{name}(input: unknown): {name}Record {{
  if (typeof input !== "object" || input === null) throw new TypeError("expected an object");
  const value = input as Record<string, unknown>;
  if (typeof value.id !== "string" || !value.id.trim()) throw new Error("id is required");
  if (typeof value.label !== "string" || value.label.length > 80) throw new Error("invalid label");
  if (typeof value.{metric} !== "number" || !Number.isFinite(value.{metric})) {{
    throw new Error("{metric} must be finite");
  }}
  const tags = Array.isArray(value.tags)
    ? [...new Set(value.tags.filter((tag): tag is string => typeof tag === "string"))]
    : [];
  return {{ id: value.id.trim() as {name}Id, label: value.label.trim(), {metric}: value.{metric}, tags }};
}}

class {name}Index {{
  readonly #records = new Map<{name}Id, {name}Record>();

  add(record: {name}Record): void {{
    if (this.#records.has(record.id)) throw new Error(`duplicate {item}: ${{record.id}}`);
    this.#records.set(record.id, Object.freeze({{ ...record, tags: [...record.tags] }}));
  }}

  find(id: {name}Id): {name}Record | undefined {{ return this.#records.get(id); }}

  highest(limit = 3): readonly {name}Record[] {{
    if (!Number.isInteger(limit) || limit < 0) throw new RangeError("limit must be non-negative");
    return [...this.#records.values()].sort((a, b) => b.{metric} - a.{metric}).slice(0, limit);
  }}
}}

// A dependency-free smoke test documents duplicate and ordering behavior.
const {lower}Index = new {name}Index();
{lower}Index.add(parse{name}({{ id: "{lower}-a", label: "First {item}", {metric}: 12, tags: ["new", "new"] }}));
{lower}Index.add(parse{name}({{ id: "{lower}-b", label: "Second {item}", {metric}: 21, tags: [] }}));
console.assert({lower}Index.highest(1)[0]?.id === "{lower}-b");
console.assert({lower}Index.find("{lower}-a" as {name}Id)?.tags.length === 1);
'''


def ts_pipeline(name: str, item: str, metric: str) -> str:
    lower = name.lower()
    return f'''// {name}: compose synchronous stages without hiding intermediate failures.
type {name}Result<T> = {{ ok: true; value: T }} | {{ ok: false; reason: string }};
type {name}Stage<A, B> = (value: A) => {name}Result<B>;

function run{name}Stages<A, B, C>(
  input: A,
  first: {name}Stage<A, B>,
  second: {name}Stage<B, C>,
): {name}Result<C> {{
  const initial = first(input);
  return initial.ok ? second(initial.value) : initial;
}}

const read{name}: {name}Stage<string, number> = (raw) => {{
  const value = Number(raw.trim());
  return Number.isFinite(value) ? {{ ok: true, value }} : {{ ok: false, reason: "not numeric" }};
}};
const bound{name}: {name}Stage<number, number> = (value) =>
  value >= 0 && value <= 1000
    ? {{ ok: true, value }}
    : {{ ok: false, reason: "{metric} outside range" }};

function partition{name}<T>(values: readonly T[], width: number): T[][] {{
  if (!Number.isInteger(width) || width < 1) throw new RangeError("width must be positive");
  const groups: T[][] = [];
  for (let cursor = 0; cursor < values.length; cursor += width) {{
    groups.push(values.slice(cursor, cursor + width));
  }}
  return groups;
}}

const {lower}Ok = run{name}Stages(" 42 ", read{name}, bound{name});
const {lower}Bad = run{name}Stages("many", read{name}, bound{name});
console.assert({lower}Ok.ok && {lower}Ok.value === 42);
console.assert(!{lower}Bad.ok && {lower}Bad.reason === "not numeric");
console.assert(JSON.stringify(partition{name}([1, 2, 3, 4, 5], 2)) === "[[1,2],[3,4],[5]]");
'''


def ts_events(name: str, item: str, metric: str) -> str:
    lower = name.lower()
    return f'''// {name}: a typed event reducer with explicit exhaustive handling.
type {name}Event =
  | {{ type: "registered"; id: string; {metric}: number }}
  | {{ type: "adjusted"; delta: number }}
  | {{ type: "archived"; reason: string }};

interface {name}State {{ id: string | null; total: number; active: boolean; notes: string[]; }}
const empty{name}: {name}State = {{ id: null, total: 0, active: false, notes: [] }};

function reduce{name}(state: {name}State, event: {name}Event): {name}State {{
  switch (event.type) {{
    case "registered":
      if (state.id !== null) throw new Error("{item} is already registered");
      return {{ id: event.id, total: event.{metric}, active: true, notes: [] }};
    case "adjusted":
      if (!state.active) throw new Error("cannot adjust an inactive {item}");
      return {{ ...state, total: Math.max(0, state.total + event.delta) }};
    case "archived":
      return {{ ...state, active: false, notes: [...state.notes, event.reason] }};
    default: {{
      const impossible: never = event;
      return impossible;
    }}
  }}
}}

function replay{name}(events: readonly {name}Event[]): {name}State {{
  return events.reduce(reduce{name}, empty{name});
}}

const {lower}State = replay{name}([
  {{ type: "registered", id: "{lower}-17", {metric}: 8 }},
  {{ type: "adjusted", delta: -3 }},
  {{ type: "archived", reason: "completed" }},
]);
console.assert({lower}State.total === 5);
console.assert({lower}State.active === false && {lower}State.notes[0] === "completed");
'''


def ts_async(name: str, item: str, metric: str) -> str:
    lower = name.lower()
    return f'''// {name}: bounded async mapping preserves input order and limits pressure.
async function map{name}Bounded<T, R>(
  values: readonly T[],
  concurrency: number,
  work: (value: T, index: number) => Promise<R>,
): Promise<R[]> {{
  if (!Number.isInteger(concurrency) || concurrency < 1) throw new RangeError("bad concurrency");
  const results = new Array<R>(values.length);
  let cursor = 0;
  async function worker(): Promise<void> {{
    while (cursor < values.length) {{
      const index = cursor++;
      results[index] = await work(values[index], index);
    }}
  }}
  await Promise.all(Array.from({{ length: Math.min(concurrency, values.length) }}, worker));
  return results;
}}

function delayFor{name}(attempt: number, baseMs = 25, ceilingMs = 2000): number {{
  if (!Number.isInteger(attempt) || attempt < 0) throw new RangeError("attempt must be an integer");
  const exponential = baseMs * 2 ** attempt;
  // Deterministic jitter makes this example easy to test while avoiding lockstep retries.
  const jitter = ((attempt * 37 + 11) % 17) / 100;
  return Math.min(ceilingMs, Math.round(exponential * (1 + jitter)));
}}

void map{name}Bounded([2, 4, 6], 2, async (value, index) => value + index).then((values) => {{
  console.assert(values.join(",") === "2,5,8");
}});
console.assert(delayFor{name}(0) >= 25);
console.assert(delayFor{name}(20) === 2000);
'''


def py_repository(name: str, item: str, metric: str) -> str:
    snake = name.lower()
    return f'''# {name}: dataclass validation and a repository with snapshot semantics.
from dataclasses import dataclass, replace
from typing import Iterable

@dataclass(frozen=True, slots=True)
class {name}Record:
    identifier: str
    label: str
    {metric}: float

    def __post_init__(self) -> None:
        if not self.identifier.strip():
            raise ValueError("identifier is required")
        if not self.label.strip():
            raise ValueError("label is required")
        if self.{metric} < 0:
            raise ValueError("{metric} cannot be negative")

class {name}Repository:
    def __init__(self, records: Iterable[{name}Record] = ()) -> None:
        self._records = {{record.identifier: record for record in records}}

    def save(self, record: {name}Record) -> None:
        self._records[record.identifier] = record

    def adjust(self, identifier: str, delta: float) -> {name}Record:
        current = self._records[identifier]
        updated = replace(current, {metric}=max(0.0, current.{metric} + delta))
        self.save(updated)
        return updated

    def snapshot(self) -> tuple[{name}Record, ...]:
        return tuple(sorted(self._records.values(), key=lambda row: row.identifier))

def test_{snake}_repository() -> None:
    first = {name}Record("{snake}-2", "Second {item}", 7.5)
    second = {name}Record("{snake}-1", "First {item}", 3.0)
    repository = {name}Repository([first, second])
    assert repository.adjust("{snake}-2", -10).{metric} == 0
    assert [row.identifier for row in repository.snapshot()] == ["{snake}-1", "{snake}-2"]
'''


def py_windows(name: str, item: str, metric: str) -> str:
    snake = name.lower()
    return f'''# {name}: iterable helpers that keep boundary behavior visible.
from collections.abc import Iterable, Iterator, Sequence
from statistics import fmean
from typing import TypeVar

T_{name} = TypeVar("T_{name}")

def batched_{snake}(values: Iterable[T_{name}], size: int) -> Iterator[tuple[T_{name}, ...]]:
    if size < 1:
        raise ValueError("size must be positive")
    batch: list[T_{name}] = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield tuple(batch)
            batch.clear()
    if batch:
        yield tuple(batch)

def rolling_{snake}_mean(values: Sequence[float], width: int) -> list[float]:
    if width < 1:
        raise ValueError("width must be positive")
    if width > len(values):
        return []
    total = sum(values[:width])
    result = [total / width]
    for entering, leaving in zip(values[width:], values):
        total += entering - leaving
        result.append(total / width)
    return result

def summarize_{snake}(rows: Iterable[dict[str, float]]) -> float | None:
    readings = [row["{metric}"] for row in rows if "{metric}" in row]
    return fmean(readings) if readings else None

def test_{snake}_windows() -> None:
    assert list(batched_{snake}(range(5), 2)) == [(0, 1), (2, 3), (4,)]
    assert rolling_{snake}_mean([2, 4, 8, 10], 2) == [3.0, 6.0, 9.0]
    assert summarize_{snake}([]) is None
'''


def py_state_machine(name: str, item: str, metric: str) -> str:
    snake = name.lower()
    return f'''# {name}: explicit transitions make invalid workflow changes testable.
from dataclasses import dataclass
from enum import Enum, auto

class {name}Status(Enum):
    DRAFT = auto()
    READY = auto()
    RUNNING = auto()
    FINISHED = auto()
    CANCELLED = auto()

_ALLOWED_{name.upper()} = {{
    {name}Status.DRAFT: {{{name}Status.READY, {name}Status.CANCELLED}},
    {name}Status.READY: {{{name}Status.RUNNING, {name}Status.CANCELLED}},
    {name}Status.RUNNING: {{{name}Status.FINISHED, {name}Status.CANCELLED}},
    {name}Status.FINISHED: set(),
    {name}Status.CANCELLED: set(),
}}

@dataclass(slots=True)
class {name}Job:
    identifier: str
    status: {name}Status = {name}Status.DRAFT
    revision: int = 0

    def transition(self, target: {name}Status) -> None:
        if target not in _ALLOWED_{name.upper()}[self.status]:
            raise ValueError(f"cannot move {{self.status.name}} to {{target.name}}")
        self.status = target
        self.revision += 1

def test_{snake}_transitions() -> None:
    job = {name}Job("{snake}-job")
    job.transition({name}Status.READY)
    job.transition({name}Status.RUNNING)
    assert job.revision == 2
    try:
        job.transition({name}Status.DRAFT)
    except ValueError as error:
        assert "cannot move" in str(error)
    else:
        raise AssertionError("reverse transition should fail")
'''


def py_graph(name: str, item: str, metric: str) -> str:
    snake = name.lower()
    return f'''# {name}: a compact directed graph and breadth-first route finder.
from collections import deque
from collections.abc import Hashable, Iterable
from typing import TypeVar

{name}Node = TypeVar("{name}Node", bound=Hashable)

class {name}Graph:
    def __init__(self) -> None:
        self._edges: dict[{name}Node, set[{name}Node]] = {{}}

    def connect(self, source: {name}Node, target: {name}Node) -> None:
        self._edges.setdefault(source, set()).add(target)
        self._edges.setdefault(target, set())

    def route(self, start: {name}Node, goal: {name}Node) -> list[{name}Node] | None:
        queue = deque([(start, [start])])
        visited = {{start}}
        while queue:
            node, path = queue.popleft()
            if node == goal:
                return path
            for neighbor in sorted(self._edges.get(node, set()), key=str):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, [*path, neighbor]))
        return None

def test_{snake}_route() -> None:
    graph: {name}Graph[str] = {name}Graph()
    graph.connect("entry", "{item}")
    graph.connect("{item}", "exit")
    graph.connect("entry", "detour")
    assert graph.route("entry", "exit") == ["entry", "{item}", "exit"]
    assert graph.route("exit", "missing") is None
'''


def build_code_corpus() -> str:
    header = '''Original TypeScript and Python training snippets authored for Murmur.
SPDX-License-Identifier: MIT
Copyright (c) 2026 Murmur contributors

Each section below is a self-contained teaching example. Identifiers are repeated
within a section so a character-level model can learn local structure and style.
'''
    ts_builders = (ts_registry, ts_pipeline, ts_events, ts_async)
    py_builders = (py_repository, py_windows, py_state_machine, py_graph)
    sections = [header]

    # Interleave languages and patterns instead of grouping near-identical examples.
    for round_index in range(4):
        for domain_index, domain in enumerate(DOMAINS):
            ts_builder = ts_builders[(round_index + domain_index) % len(ts_builders)]
            py_builder = py_builders[(round_index * 3 + domain_index) % len(py_builders)]
            candidate_sections = [
                f"// ===== TypeScript example {round_index + 1}.{domain_index + 1} =====\n"
                + ts_builder(*domain),
                f"# ===== Python example {round_index + 1}.{domain_index + 1} =====\n"
                + py_builder(*domain),
            ]
            for candidate in candidate_sections:
                prospective = normalize("\n\n".join(sections + [textwrap.dedent(candidate).strip()]))
                if len(prospective.encode("utf-8")) > CODE_TARGET and len(
                    normalize("\n\n".join(sections)).encode("utf-8")
                ) >= CODE_MIN:
                    final = normalize("\n\n".join(sections))
                    if len(final.encode("utf-8")) > CODE_MAX:
                        raise ValueError("Generated code corpus exceeds 100 KiB")
                    return final
                sections.append(textwrap.dedent(candidate).strip())

    final = normalize("\n\n".join(sections))
    if not CODE_MIN <= len(final.encode("utf-8")) <= CODE_MAX:
        raise ValueError("Generated code corpus is outside the requested 60–100 KiB range")
    return final


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def printable_character(char: str) -> str:
    if char == "\n":
        return "\\n"
    if char == "\t":
        return "\\t"
    return repr(char)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    dropped_reports: dict[str, dict[str, int]] = {}

    for book in BOOKS:
        raw, source = fetch_book(int(book["ebook"]))
        clean = strip_gutenberg_wrapper(raw)
        clean = cap_at_paragraph(clean, BOOK_LIMIT)
        clean, dropped = drop_rare_characters(clean)
        # Filtering cannot add bytes, but normalization is deliberately checked.
        clean = cap_at_paragraph(clean, BOOK_LIMIT)
        if "project gutenberg" in clean.casefold():
            raise ValueError(f"Trademark mention remains in {book['file']}")
        write_text(OUTPUT_DIR / str(book["file"]), clean)
        dropped_reports[str(book["id"])] = dropped
        entries.append(
            {
                "id": book["id"],
                "title": book["title"],
                "source": source,
                "license": "Public domain (Project Gutenberg text, trademark removed)",
                "chars": len(clean),
                "vocab": len(set(clean)),
                "file": book["file"],
            }
        )

    code = build_code_corpus()
    write_text(OUTPUT_DIR / "code.txt", code)
    entries.append(
        {
            "id": "code",
            "title": "Original TypeScript and Python Snippets",
            "source": "Authored for Murmur",
            "license": "MIT",
            "chars": len(code),
            "vocab": len(set(code)),
            "file": "code.txt",
        }
    )

    index_path = OUTPUT_DIR / "index.json"
    index_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Built corpora:")
    for entry in entries:
        byte_size = (OUTPUT_DIR / str(entry["file"])).stat().st_size
        print(f"  {entry['id']:<17} {byte_size:>7} bytes  {entry['chars']:>7} chars  vocab {entry['vocab']}")
    print("Dropped rare characters from Gutenberg texts (character=count):")
    for book_id, dropped in dropped_reports.items():
        rendered = ", ".join(
            f"{printable_character(char)}={count}"
            for char, count in sorted(dropped.items(), key=lambda pair: ord(pair[0]))
        )
        print(f"  {book_id}: {rendered or 'none'}")


if __name__ == "__main__":
    main()
