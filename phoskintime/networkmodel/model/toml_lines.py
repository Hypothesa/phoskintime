"""Line numbers of the tables, array-of-tables entries and keys of a TOML file, for error messages.

`tomllib` reads a file but forgets where each value was. This module reads the same text with tomlkit, which keeps
the document's own text item by item, and finds the line of

- a table header (``[ptm]``),
- the n-th entry of an array of tables (``[[reactions]]`` #n, counted from 1),
- a key inside either of them, or at the top level.

`locate_message` reads the place out of one of the mechanism-file messages (``[[reactions]] #3 (kind): rate ...``,
``[ptm] name must ...``) and returns its line, so `mechanism.load` can say ``file:line: message``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

#: "[[reactions]] #3", "[[parameters]] #2" in a message
_ENTRY = re.compile(r"\[\[([A-Za-z_][A-Za-z0-9_]*)\]\] #(\d+)")
#: "[ptm]", "[forms]" in a message
_TABLE = re.compile(r"(?<!\[)\[([A-Za-z_][A-Za-z0-9_]*)\](?!\])")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass
class Lines:
    """Where things are in one TOML text (1-based line numbers)."""

    tables: dict = field(default_factory=dict)        # name -> header line
    entries: dict = field(default_factory=dict)       # (name, n) -> header line of the n-th [[name]]
    keys: dict = field(default_factory=dict)          # (owner, key) -> line; owner None, name or (name, n)

    def of(self, owner, key=None):
        """The line of ``key`` in ``owner`` (its header when the key is not found or not given), else None."""
        if key is not None and (owner, key) in self.keys:
            return self.keys[(owner, key)]
        if isinstance(owner, tuple):
            return self.entries.get(owner)
        if owner is None:
            return None
        return self.tables.get(owner)


def _line_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _keys_in(text: str, start: int, end: int, owner, keys, out: dict) -> None:
    """Record the line of each of ``keys`` defined between ``start`` and ``end`` of ``text``."""
    for k in keys:
        m = re.compile(rf"(?m)^[ \t]*(?:\"{re.escape(k)}\"|'{re.escape(k)}'|{re.escape(k)})[ \t]*=").search(
            text, start, end)
        if m:
            out[(owner, k)] = _line_at(text, m.start())


def scan(text: str) -> Lines:
    """The line numbers of ``text`` (a TOML document); an empty `Lines` when tomlkit cannot read it."""
    import tomlkit
    from tomlkit.exceptions import TOMLKitError
    from tomlkit.items import AoT, Table

    lines = Lines()
    try:
        doc = tomlkit.parse(text)
    except TOMLKitError:
        return lines
    cursor = 0
    top_keys = []
    for key, item in doc.body:
        if key is None:
            continue
        name = key.key
        if isinstance(item, AoT):
            header = re.compile(rf"(?m)^[ \t]*\[\[[ \t]*{re.escape(name)}[ \t]*\]\]")
            for n, table in enumerate(item.body, start=1):
                m = header.search(text, cursor)
                if m is None:
                    break
                lines.entries[(name, n)] = _line_at(text, m.start())
                body_start = text.find("\n", m.end()) + 1 or len(text)
                body_end = body_start + len(table.as_string())
                _keys_in(text, body_start, body_end, (name, n), list(table.keys()), lines.keys)
                cursor = max(body_start, body_end)
        elif isinstance(item, Table) and not item.is_super_table():
            m = re.compile(rf"(?m)^[ \t]*\[[ \t]*{re.escape(name)}[ \t]*\]").search(text, cursor)
            if m is None:
                continue
            lines.tables[name] = _line_at(text, m.start())
            body_start = text.find("\n", m.end()) + 1 or len(text)
            body_end = body_start + len(item.as_string())
            _keys_in(text, body_start, body_end, name, list(item.keys()), lines.keys)
            cursor = max(body_start, body_end)
        else:
            top_keys.append(name)
    first_table = min([*lines.tables.values(), *lines.entries.values()], default=None)
    end = len(text) if first_table is None else sum(len(s) + 1 for s in text.split("\n")[: first_table - 1])
    _keys_in(text, 0, end, None, top_keys, lines.keys)
    return lines


def locate_message(lines: Lines, message: str):
    """The line a mechanism-file message points at (its first ``[[name]] #n`` or ``[name]``, and the first key of
    that entry the message names), else None."""
    m = _ENTRY.search(message)
    if m:
        owner = (m.group(1), int(m.group(2)))
        rest = message[m.end():]
    else:
        t = _TABLE.search(message)
        if t is None or t.group(1) not in lines.tables:
            words = _WORD.findall(message.split(":", 1)[0] if ":" in message else message)
            for w in words:  # a top-level key ("format must be ...")
                if (None, w) in lines.keys:
                    return lines.keys[(None, w)]
            return None
        owner = t.group(1)
        rest = message[t.end():]
    # the first key of the owner the rest of the message names ("rate must be", "per must be one of")
    rest = re.sub(r"\([^)]*\)", " ", rest.split(";", 1)[0])
    for w in _WORD.findall(rest):
        if (owner, w) in lines.keys:
            return lines.keys[(owner, w)]
    return lines.of(owner)
