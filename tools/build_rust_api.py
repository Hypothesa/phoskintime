#!/usr/bin/env python3
"""Write the Rust API page of the documentation (docs/Documentation/rust_api.md) from the crate's own doc comments.

The page follows rustdoc's layout -- the crate's module documentation, then its Enums, Structs (with their public
fields and methods), Functions and the C ABI exports the WebAssembly module offers -- with every item's signature as
a Rust code block and its ``///`` text below it, so the documentation of the Rust code reads as rustdoc would show
it. The text comes from ``rust/cpdust/src/lib.rs`` alone: edit the doc comments there, then run
``pixi run build-rust-api``; tests/test_rust_api_docs.py fails when the page and the source disagree.

Only the public items are listed (``pub``, outside ``#[cfg(test)]``). Function bodies are left out.

    python tools/build_rust_api.py           # write the page
    python tools/build_rust_api.py --check   # exit 1 if the page is not current
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "rust" / "cpdust"
SOURCE = CRATE / "src" / "lib.rs"
PAGE = ROOT / "docs" / "Documentation" / "rust_api.md"


@dataclass
class Item:
    """One public item: its kind, name, signature, doc text and (for structs and enums) its members."""

    kind: str  # "enum", "struct", "fn", "extern"
    name: str
    signature: str
    doc: str
    attrs: list = field(default_factory=list)
    members: list = field(default_factory=list)  # (signature, doc) of fields and variants
    methods: list = field(default_factory=list)  # (signature, doc) of the public methods of its impl block


def _crate_version(manifest: Path) -> tuple[str, str]:
    import tomllib

    pkg = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]
    return str(pkg["name"]), str(pkg["version"])


def _doc(lines: list) -> str:
    """The text of consecutive ``///`` lines, as rustdoc's Markdown."""
    return "\n".join(re.sub(r"^\s*/// ?", "", ln) for ln in lines).strip()


def _signature(lines: list, start: int) -> tuple[str, int]:
    """The item's signature from ``lines[start]`` up to its ``{`` or ``;`` (the body left out)."""
    sig, i = [], start
    while i < len(lines):
        ln = lines[i]
        cut = min([p for p in (ln.find("{"), ln.find(";")) if p >= 0], default=-1)
        if cut >= 0:
            sig.append(ln[:cut].rstrip())
            break
        sig.append(ln.rstrip())
        i += 1
    return " ".join(s.strip() for s in sig if s.strip()), i


def _block_end(lines: list, start: int) -> int:
    """The index of the line closing the brace block that opens on or after ``lines[start]``."""
    depth, opened = 0, False
    for i in range(start, len(lines)):
        code = re.sub(r"//.*", "", lines[i])
        depth += code.count("{") - code.count("}")
        opened |= "{" in code
        if opened and depth <= 0:
            return i
    return len(lines) - 1


def parse(text: str) -> tuple[str, list]:
    """The crate documentation (``//!``) and its public items, in source order."""
    lines = text.splitlines()
    crate_doc = _doc([ln.replace("//!", "///", 1) for ln in lines if ln.startswith("//!")])
    items, impls = [], {}
    doc, attrs, i = [], [], 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("#[cfg(test)]"):
            break  # the tests module ends the public surface
        if s.startswith("///"):
            doc.append(ln)
        elif s.startswith("#["):
            attrs.append(s)
        elif re.match(r"pub (unsafe )?extern \"C\" fn ", s):
            sig, _ = _signature(lines, i)
            items.append(Item("extern", re.search(r"fn (\w+)", sig)[1], sig, _doc(doc), attrs))
            i = _block_end(lines, i)
            doc, attrs = [], []
        elif re.match(r"pub fn ", s):
            sig, _ = _signature(lines, i)
            items.append(Item("fn", re.search(r"fn (\w+)", sig)[1], sig, _doc(doc), attrs))
            i = _block_end(lines, i)
            doc, attrs = [], []
        elif re.match(r"pub (struct|enum) ", s):
            kind, name = re.match(r"pub (struct|enum) (\w+)", s).groups()
            end = _block_end(lines, i)
            item = Item(kind, name, f"pub {kind} {name}", _doc(doc), attrs)
            mdoc = []
            for body in lines[i + 1:end]:
                b = body.strip()
                if b.startswith("///"):
                    mdoc.append(body)
                elif kind == "struct" and b.startswith("pub "):
                    item.members.append((b.rstrip(","), _doc(mdoc)))
                    mdoc = []
                elif kind == "enum" and re.match(r"\w+", b):
                    item.members.append((b.rstrip(","), _doc(mdoc)))
                    mdoc = []
                elif b:
                    mdoc = []
            items.append(item)
            i = end
            doc, attrs = [], []
        elif re.match(r"impl (\w+)", s):
            name = re.match(r"impl (\w+)", s)[1]
            end = _block_end(lines, i)
            mdoc, j = [], i + 1
            while j < end:
                b = lines[j].strip()
                if b.startswith("///"):
                    mdoc.append(lines[j])
                elif b.startswith("#["):
                    pass
                elif b.startswith("pub fn "):
                    sig, _ = _signature(lines, j)
                    impls.setdefault(name, []).append((sig, _doc(mdoc)))
                    j = _block_end(lines, j)
                    mdoc = []
                elif b:
                    if re.match(r"(fn|const|type) ", b):  # a private method: skip its body
                        j = _block_end(lines, j)
                    mdoc = []
                j += 1
            i = end
            doc, attrs = [], []
        elif s:
            doc, attrs = [], []
        i += 1
    for item in items:
        item.methods = impls.get(item.name, [])
    return crate_doc, items


def _summary(doc: str) -> str:
    """rustdoc's summary line: the first sentence of the first paragraph (headings skipped)."""
    para = []
    for ln in doc.splitlines():
        if ln.startswith("#"):
            if para:
                break
            continue
        if not ln.strip():
            if para:
                break
            continue
        para.append(ln.strip())
    text = " ".join(para)
    m = re.search(r"(.+?\.)(\s|$)", text)
    return (m[1] if m else text).replace("|", "\\|")


def _body(doc: str) -> str:
    """An item's documentation with its own sections (rustdoc's ``# Safety``, ``# Panics``, ...) as sub-headings."""
    return re.sub(r"^#+ (.+)$", r"#### \1", doc, flags=re.M)


def _derives(attrs: list) -> str:
    found = [re.search(r"derive\((.*)\)", a)[1] for a in attrs if a.startswith("#[derive(")]
    return f"#[derive({', '.join(found)})]\n" if found else ""


def render(crate_doc: str, items: list, name: str, version: str) -> str:
    """The page, in rustdoc's order: crate docs, Enums, Structs, Functions, then the C ABI."""
    out = [f"# Crate `{name}` (Rust API)", "",
           "<!-- generated by tools/build_rust_api.py from rust/cpdust/src/lib.rs; do not edit by hand -->", "",
           f"`{name} {version}` · source: [`rust/cpdust/src/lib.rs`]"
           f"(https://github.com/bibymaths/phoskintime/blob/develop/rust/cpdust/src/lib.rs) · "
           "no dependencies · built to WebAssembly as `phoskintime/networkmodel/app/static/cpdust.wasm`, which the "
           "Explorer loads to mark changepoints in a curve.", "",
           "```sh", "# tests (the three solvers give the same optimum) and rustdoc's own HTML",
           "cargo test --release --manifest-path rust/cpdust/Cargo.toml",
           "cargo doc --no-deps --open --manifest-path rust/cpdust/Cargo.toml",
           "# the WebAssembly module of the Explorer",
           "cargo build --release --target wasm32-unknown-unknown --manifest-path rust/cpdust/Cargo.toml", "```", "",
           crate_doc, ""]
    sections = (("Enums", "enum"), ("Structs", "struct"), ("Functions", "fn"))
    summary = []
    for title, kind in sections + (("C ABI (WebAssembly exports)", "extern"),):
        group = [it for it in items if it.kind == kind]
        if group:
            summary.append(f"| **{title}** | |")
            summary += [f"| [`{it.name}`](#{kind}-{it.name.lower()}) | {_summary(it.doc)} |"
                        for it in group]
    out += ["## Items", "", "| item | summary |", "|---|---|", *summary, ""]
    for title, kind in sections:
        group = [it for it in items if it.kind == kind]
        if not group:
            continue
        out += [f"## {title}", ""]
        for it in group:
            out += [f"### {kind} `{it.name}` {{ #{kind}-{it.name.lower()} }}", ""]
            if kind in ("struct", "enum"):
                body = [f"    {m}," for m, _ in it.members]
                hidden = kind == "struct" and not it.members
                block = (f"{_derives(it.attrs)}{it.signature} {{ /* private fields */ }}" if hidden else
                         f"{_derives(it.attrs)}{it.signature} {{\n" + "\n".join(body) +
                         ("\n    /* private fields */" if kind == "struct" and len(body) == 0 else "") + "\n}")
                out += ["```rust", block, "```", ""]
            else:
                out += ["```rust", it.signature, "```", ""]
            if it.doc:
                out += [_body(it.doc), ""]
            if it.members:
                out += [f"**{'Fields' if kind == 'struct' else 'Variants'}**", ""]
                for m, d in it.members:
                    label = re.sub(r"^pub ", "", m).split(":")[0].strip() if kind == "struct" else m
                    out += [f"- `{label}`" + (f" — {d}" if d else ""), ""]
            if it.methods:
                out += [f"**Implementations** — `impl {it.name}`", ""]
                for sig, d in it.methods:
                    out += ["```rust", sig, "```", ""] + ([d, ""] if d else [])
    ext = [it for it in items if it.kind == "extern"]
    if ext:
        out += ["## C ABI (WebAssembly exports)", "",
                "`#[unsafe(no_mangle)] extern \"C\"` functions: what the Explorer calls in `cpdust.wasm` "
                "(`phoskintime/networkmodel/app/static/`). Values cross as `f64` buffers the caller allocates with "
                "`cp_alloc` and frees with `cp_free`.", ""]
        for it in ext:
            out += [f"### fn `{it.name}` {{ #extern-{it.name.lower()} }}", "", "```rust", it.signature, "```", ""]
            if it.doc:
                out += [_body(it.doc), ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).rstrip() + "\n"


def build() -> str:
    """The page as it should be now."""
    name, version = _crate_version(CRATE / "Cargo.toml")
    crate_doc, items = parse(SOURCE.read_text(encoding="utf-8"))
    return render(crate_doc, items, name, version)


def main(argv: list) -> int:
    text = build()
    if "--check" in argv:
        current = PAGE.read_text(encoding="utf-8") if PAGE.exists() else ""
        if current != text:
            print(f"{PAGE.relative_to(ROOT)} is not current: run pixi run build-rust-api", file=sys.stderr)
            return 1
        return 0
    PAGE.write_text(text, encoding="utf-8")
    print(f"Written: {PAGE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
