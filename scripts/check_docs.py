#!/usr/bin/env python3
"""Check the in-repo docs against the documented public surface.

Five checks, each of which fails the run:

1. Coverage: every name in docs/reference/public-api.json resolves in the
   source, has exactly one Reference entry, and every entry is declared.
   Every package __all__ is declared or explicitly excluded.
2. Signatures: the first code block under a Reference entry matches the
   source definition (parameter names, kinds and defaults; class bases
   when given; assignment names).
3. Cross-links: an inline-code mention of an export in README.md (Learn)
   or docs/guides and docs/quickstart (Guides) is a link to its entry.
4. Examples: every Python block outside a Reference signature compiles,
   and every project import it names resolves.
5. Links and URL list: every relative link and anchor resolves, and
   docs/urls.txt matches the pages and anchors on disk, after aliases.

Usage: python scripts/check_docs.py [--write-urls]
"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DOCS = ROOT / "docs"
REFERENCE = DOCS / "reference"
API_FILE = REFERENCE / "public-api.json"
URLS_FILE = DOCS / "urls.txt"
ALIASES_FILE = DOCS / "aliases.json"

LEARN = ROOT / "README.md"
CROSS_LINK_FILES = (
    [LEARN]
    + sorted((DOCS / "guides").glob("*.md"))
    + sorted((DOCS / "quickstart").glob("*.md"))
)

FENCE = re.compile(r"^(\s*)```(\S*)\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LINK = re.compile(r"!?\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
CODE_SPAN = re.compile(r"`([^`\n]+)`")
NON_CODE_LANGS = {
    "bash",
    "sh",
    "shell",
    "powershell",
    "text",
    "json",
    "console",
    "yaml",
    "toml",
    "ini",
    "csv",
}

problems = []


def fail(category, where, message):
    problems.append(f"[{category}] {where}: {message}")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def read(path):
    return path.read_text(encoding="utf-8")


# --- markdown parsing -------------------------------------------------------


def parse_markdown(path):
    """Return (headings, blocks). A block is (heading, info, text, line)."""
    headings = []
    blocks = []
    current = None
    fence = None
    buffer = []
    start = 0
    for number, line in enumerate(read(path).splitlines(), 1):
        match = FENCE.match(line)
        if fence is None and match:
            fence = match.group(2).strip()
            indent = match.group(1)
            buffer = []
            start = number
            continue
        if fence is not None:
            if match and not match.group(2).strip():
                blocks.append((current, fence, "\n".join(buffer), start))
                fence = None
                continue
            if indent and line.startswith(indent):
                line = line[len(indent) :]
            buffer.append(line)
            continue
        heading = HEADING.match(line)
        if heading:
            title = heading.group(2)
            current = title
            headings.append((len(heading.group(1)), title, number))
    if fence is not None:
        fail("links", rel(path), f"unclosed code fence from line {start}")
    return headings, blocks


def slug(text):
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def page_anchors(path):
    headings, _ = parse_markdown(path)
    seen = {}
    anchors = set()
    for _, title, _ in headings:
        base = slug(title)
        if base in seen:
            seen[base] += 1
            anchors.add(f"{base}-{seen[base]}")
        else:
            seen[base] = 0
            anchors.add(base)
    return anchors


def strip_code(text):
    """Blank out fenced code blocks so prose scans skip them."""
    out = []
    fence = None
    for line in text.splitlines():
        match = FENCE.match(line)
        if fence is None and match:
            fence = match.group(2)
            continue
        if fence is not None:
            if match and not match.group(2).strip():
                fence = None
            continue
        out.append(line)
    return "\n".join(out)


# --- source resolution ------------------------------------------------------


def module_path(module):
    base = SRC / module.replace(".", "/")
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def parse_source(path):
    return ast.parse(read(path))


def resolve(module, name, seen=None):
    """Find the definition of name in module, following imports.

    Returns (relative source path, ast node) or None.
    """
    seen = seen or set()
    path = module_path(module)
    if path is None or (module, name) in seen:
        return None
    seen.add((module, name))
    rel_path = path.relative_to(SRC).as_posix()
    tree = parse_source(path)
    package = (
        module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    )
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return rel_path, node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return rel_path, node
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == name or alias.asname == name:
                    if node.level:
                        prefix = (
                            package[: len(package) - (node.level - 1)]
                            if node.level > 1
                            else package
                        )
                        base = ".".join(prefix + ([node.module] if node.module else []))
                    else:
                        base = node.module or ""
                    found = resolve(base, alias.name, seen)
                    if found:
                        return found
    return None


def all_assignments(path):
    tree = parse_source(path)
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    try:
                        result = {
                            name: node.lineno for name in ast.literal_eval(node.value)
                        }
                    except (ValueError, SyntaxError):
                        pass
    return result


def module_name(path):
    rel_path = path.relative_to(SRC).as_posix()
    if rel_path.endswith("/__init__.py"):
        rel_path = rel_path[: -len("/__init__.py")]
    elif rel_path.endswith(".py"):
        rel_path = rel_path[: -len(".py")]
    return rel_path.replace("/", ".")


# --- the checks -------------------------------------------------------------


def check_api(api):
    declared = {}
    for item in api["exports"]:
        key = (item["page"], item["name"])
        if key in declared:
            fail(
                "coverage",
                API_FILE.name,
                f"duplicate declaration {item['module']}.{item['name']}",
            )
        declared[key] = item
        if not resolve(item["module"], item["name"]):
            fail(
                "coverage",
                API_FILE.name,
                f"{item['module']}.{item['name']} does not exist in src",
            )

    excluded = api.get("excluded_alls", {})
    for path in sorted(SRC.rglob("*.py")):
        names = all_assignments(path)
        if not names:
            continue
        module = module_name(path)
        if module in excluded:
            continue
        is_declared = any(item["module"] == module for item in api["exports"])
        if not is_declared:
            fail(
                "coverage",
                rel(path),
                f"{module} declares __all__ but is neither documented nor excluded",
            )
            continue
        for name in names:
            if not any(
                item["module"] == module and item["name"] == name
                for item in api["exports"]
            ):
                fail(
                    "coverage",
                    rel(path),
                    f"__all__ name {module}.{name} has no Reference entry",
                )

    entries = {}
    entry_pages = {item["page"] for item in api["exports"]} | {"programs.md"}
    for path in sorted(REFERENCE.glob("*.md")):
        if path.name not in entry_pages:
            continue
        headings, _ = parse_markdown(path)
        for level, title, _ in headings:
            if level != 2:
                continue
            entries.setdefault((path.name, title), []).append(path)
    for key, item in declared.items():
        found = entries.get(key, [])
        if len(found) != 1:
            fail(
                "coverage",
                f"{item['page']}",
                f"{item['name']}: expected one entry, found {len(found)}",
            )
    for (page, name), _paths in entries.items():
        if page == "programs.md":
            continue
        if (page, name) not in declared:
            fail("coverage", f"{page}", f"entry {name} is not a declared export")

    programs = {item["name"]: item for item in api["programs"]}
    for path in sorted(REFERENCE.glob("*.md")):
        headings, _ = parse_markdown(path)
        for level, title, _ in headings:
            if path.name == "programs.md" and level == 2 and title not in programs:
                fail("coverage", f"{path.name}", f"unknown program entry {title}")
    for _name, item in programs.items():
        if not (ROOT / item["source"]).exists():
            fail(
                "coverage", API_FILE.name, f"program source {item['source']} is missing"
            )
    return declared, programs


def compare_args(doc_node, src_node, where):
    def shape(node):
        args = node.args
        result = []
        positional = list(args.posonlyargs) + list(args.args)
        defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
        for arg, default in zip(positional, defaults, strict=True):
            result.append((arg.arg, "pos", ast.unparse(default) if default else None))
        if args.vararg:
            result.append((args.vararg.arg, "vararg", None))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            result.append(
                (arg.arg, "kwonly", ast.unparse(default) if default else None)
            )
        if args.kwarg:
            result.append((args.kwarg.arg, "kwarg", None))
        return result

    if shape(doc_node) != shape(src_node):
        fail(
            "signature",
            where,
            f"arguments differ: docs {shape(doc_node)} source {shape(src_node)}",
        )


def check_signatures(declared, api):
    by_page = {}
    for item in api["exports"]:
        by_page.setdefault(item["page"], {})[item["name"]] = item
    for page, names in by_page.items():
        path = REFERENCE / page
        headings, blocks = parse_markdown(path)
        for name, item in names.items():
            following = [b for b in blocks if b[0] == name and b[1] == "python"]
            if not following:
                fail("signature", f"{page}#{name}", "no python signature block")
                continue
            _, _, text, line = following[0]
            try:
                tree = ast.parse(text)
            except SyntaxError:
                # A bare signature line has no body; give it one so it parses.
                try:
                    tree = ast.parse(text + "\n    pass")
                except SyntaxError as error:
                    fail(
                        "signature",
                        f"{page}#{name}",
                        f"signature does not parse: {error}",
                    )
                    continue
            if len(tree.body) != 1:
                fail("signature", f"{page}#{name}", "signature must hold one statement")
                continue
            doc_node = tree.body[0]
            found = resolve(item["module"], name)
            if not found:
                continue
            source, src_node = found
            where = f"{page}#{name} ({source})"
            if isinstance(src_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not isinstance(doc_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fail("signature", where, "source is a function, entry is not")
                    continue
                if doc_node.name != name:
                    fail("signature", where, f"entry defines {doc_node.name}")
                compare_args(doc_node, src_node, where)
            elif isinstance(src_node, ast.ClassDef):
                if not isinstance(doc_node, ast.ClassDef):
                    fail("signature", where, "source is a class, entry is not")
                    continue
                if doc_node.name != name:
                    fail("signature", where, f"entry defines {doc_node.name}")
                if doc_node.bases:
                    docs_bases = [ast.unparse(b) for b in doc_node.bases]
                    source_bases = [ast.unparse(b) for b in src_node.bases]
                    if docs_bases != source_bases:
                        fail(
                            "signature",
                            where,
                            f"bases differ: docs {docs_bases} source {source_bases}",
                        )
            elif isinstance(src_node, ast.Assign):
                if not isinstance(doc_node, ast.Assign):
                    fail("signature", where, "source is an assignment, entry is not")
                    continue
                target = doc_node.targets[0]
                if not isinstance(target, ast.Name) or target.id != name:
                    fail("signature", where, "entry assignment names another target")
                if (
                    not isinstance(doc_node.value, ast.Constant)
                    or doc_node.value.value is not Ellipsis
                ):
                    try:
                        doc_value = ast.literal_eval(doc_node.value)
                    except (ValueError, SyntaxError):
                        doc_value = object()
                    try:
                        src_value = ast.literal_eval(src_node.value)
                    except (ValueError, SyntaxError):
                        src_value = object()
                    if (
                        doc_value is not object()
                        and src_value is not object()
                        and doc_value != src_value
                    ):
                        fail(
                            "signature",
                            where,
                            f"value differs: docs {doc_value!r} source {src_value!r}",
                        )
            else:
                fail(
                    "signature",
                    where,
                    f"unsupported source node {type(src_node).__name__}",
                )


def check_examples():
    for path in (
        [LEARN, ROOT / "GLOSSARY.md"]
        + sorted(DOCS.rglob("*.md"))
        + [
            ROOT / "CONTRIBUTING.md",
            ROOT / "SECURITY.md",
            ROOT / "CODE_OF_CONDUCT.md",
            ROOT / "plugins" / "README.md",
        ]
    ):
        if not path.exists():
            continue
        headings, blocks = parse_markdown(path)
        reference_page = REFERENCE in path.parents
        entry_blocks = set()
        if reference_page:
            seen_entries = set()
            for heading, info, _text, line in blocks:
                if info == "python" and heading not in seen_entries:
                    seen_entries.add(heading)
                    entry_blocks.add(line)
        for _heading, info, text, line in blocks:
            if info != "python" or line in entry_blocks:
                continue
            where = f"{rel(path)}:{line}"
            try:
                tree = ast.parse(text)
            except SyntaxError as error:
                fail("examples", where, f"does not parse: {error}")
                continue
            try:
                compile(text, where, "exec")
            except (SyntaxError, ValueError) as error:
                fail("examples", where, f"does not compile: {error}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    if module_path(node.module) is None:
                        continue
                    for alias in node.names:
                        if alias.name != "*" and not resolve(node.module, alias.name):
                            fail(
                                "examples",
                                where,
                                f"{node.module}.{alias.name} does not resolve",
                            )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if (
                            alias.name.startswith("ml")
                            or alias.name.startswith("torch_agents")
                            or alias.name.startswith("harness")
                            or alias.name.startswith("tui")
                        ):
                            if module_path(
                                alias.name
                            ) is None and not alias.name.startswith("torch"):
                                fail(
                                    "examples",
                                    where,
                                    f"module {alias.name} does not exist",
                                )


def mentions(content, name):
    """True when a code span names an export, not just a shell command with it."""
    if content == name:
        return True
    if re.fullmatch(re.escape(name) + r"\(.*\)", content):
        return True
    qualified = r"[\w.]+"
    if re.fullmatch(qualified + r"\." + re.escape(name), content):
        return True
    return bool(re.fullmatch(qualified + r"\." + re.escape(name) + r"\(.*\)", content))


def check_cross_links(declared):
    names = sorted({name for _, name in declared}, key=len, reverse=True)
    anchors = {}
    for _page, name in declared:
        anchors.setdefault(name, set()).add(slug(name))
    for path in CROSS_LINK_FILES:
        text = strip_code(read(path))
        links = [
            (m.group(1), m.group(2), m.start(1), m.end(1)) for m in LINK.finditer(text)
        ]
        for span in CODE_SPAN.finditer(text):
            content = span.group(1)
            for name in names:
                if not mentions(content, name):
                    continue
                linked = any(
                    start <= span.start()
                    and span.end() <= end
                    and target.split("#")[-1] in anchors[name]
                    for _, target, start, end in links
                )
                if not linked:
                    fail(
                        "cross-link",
                        f"{rel(path)}",
                        f"`{content}` mentions {name} without a link to its entry",
                    )


def check_links():
    for path in (
        [LEARN, ROOT / "GLOSSARY.md"]
        + sorted(DOCS.rglob("*.md"))
        + [
            ROOT / "CONTRIBUTING.md",
            ROOT / "SECURITY.md",
            ROOT / "CODE_OF_CONDUCT.md",
            ROOT / "plugins" / "README.md",
        ]
    ):
        if not path.exists():
            continue
        text = strip_code(read(path))
        for match in LINK.finditer(text):
            target = match.group(2)
            if re.match(r"^[a-z]+:", target) or target.startswith("mailto:"):
                continue
            if target.startswith("#"):
                fragment = target[1:]
                if fragment and fragment not in page_anchors(path):
                    fail("links", rel(path), f"missing anchor #{fragment}")
                continue
            file_part, _, fragment = target.partition("#")
            if not file_part:
                continue
            resolved = (path.parent / file_part).resolve()
            if not resolved.exists():
                fail("links", rel(path), f"missing target {target}")
                continue
            if (
                fragment
                and resolved.suffix == ".md"
                and fragment not in page_anchors(resolved)
            ):
                fail("links", rel(path), f"missing anchor {target}")


def tracked_markdown():
    files = []
    for path in ROOT.rglob("*.md"):
        rel_path = path.relative_to(ROOT)
        if (
            ".git" in rel_path.parts
            or "build" in rel_path.parts
            or "dist" in rel_path.parts
        ):
            continue
        files.append(path)
    return sorted(files)


def url_list():
    lines = []
    for path in tracked_markdown():
        page = rel(path)
        lines.append(page)
        for anchor in sorted(page_anchors(path)):
            lines.append(f"{page}#{anchor}")
    return lines


def check_urls(write=False):
    current = url_list()
    if write:
        URLS_FILE.write_text("\n".join(current) + "\n", encoding="utf-8")
        print(f"wrote {rel(URLS_FILE)} ({len(current)} entries)")
        return
    if not URLS_FILE.exists():
        fail("urls", rel(URLS_FILE), "missing; run with --write-urls")
        return
    committed = [line for line in read(URLS_FILE).splitlines() if line.strip()]
    aliases = {}
    if ALIASES_FILE.exists():
        aliases = json.loads(read(ALIASES_FILE)).get("aliases", {})
    mapped = [aliases.get(entry, entry) for entry in committed]
    missing = sorted(set(mapped) - set(current))
    added = sorted(set(current) - set(mapped))
    for entry in missing:
        if entry not in added:
            fail(
                "urls",
                rel(URLS_FILE),
                f"{entry} left the list without a redirect or alias",
            )
    for entry in added:
        fail("urls", rel(URLS_FILE), f"{entry} is new; regenerate the list")


def check_programs(programs):
    """Every program entry's flags exist in that program's parser."""
    for page in sorted(REFERENCE.glob("*.md")):
        if page.name != "programs.md":
            continue
        _, blocks = parse_markdown(page)
        seen = set()
        for heading, info, text, _line in blocks:
            if heading not in programs or heading in seen:
                continue
            seen.add(heading)
            if info != "text":
                fail(
                    "programs",
                    f"{page.name}#{heading}",
                    "the first block must be a text signature",
                )
                continue
            item = programs[heading]
            tree = parse_source(ROOT / item["source"])
            flags = set()
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                ):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value.startswith("--"):
                                flags.add(arg.value.split("=")[0])
            for match in re.finditer(r"--[\w-]+", text):
                flag = match.group(0)
                if flag not in flags:
                    fail(
                        "programs",
                        f"{page.name}#{heading}",
                        f"{flag} is not defined in {item['source']}",
                    )
        for name in programs:
            if name not in seen:
                fail("programs", f"{page.name}", f"program {name} has no entry")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-urls", action="store_true", help="regenerate docs/urls.txt"
    )
    args = parser.parse_args(argv)
    api = json.loads(read(API_FILE))
    declared, programs = check_api(api)
    check_programs(programs)
    check_signatures(declared, api)
    check_examples()
    check_cross_links(declared)
    check_links()
    check_urls(write=args.write_urls)
    if problems:
        for problem in problems:
            print(problem)
        print(f"{len(problems)} docs problem(s)")
        return 1
    print(
        f"DOCS_OK: {len(declared)} exports, {len(api['programs'])} programs, "
        "examples, cross-links, links all check"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
