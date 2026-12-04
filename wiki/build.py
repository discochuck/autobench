#!/usr/bin/env python3
"""Build a local, searchable wiki from the benchmark files on disk."""

import argparse
import fcntl
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime
from html import escape, unescape
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".autobench/wiki"
MODEL_LAB = Path.home() / "models/amd-llm"
ARCHIVE = MODEL_LAB / "inference-optimisation"
DATA_SUFFIXES = set(".json .jsonl .csv .tsv .toml .yaml .yml .txt .log .stderr .stdout .sha256 .html .png .svg .webp .wav .flac .mp3 .zip .gz .zst".split())
SKIP_DIRS = {".git", "__pycache__", "node_modules", "source", "build", ".venv"}
BOOKKEEPING = {"README.md", "AGENTS.md"}
LINK_ATTRIBUTE = re.compile(r'(href|src)="([^"]*)"')
STYLE = """
:root{color-scheme:light dark;font:16px/1.6 system-ui;--accent:light-dark(#075c68,#76d8df);
--line:light-dark(#d4e0e4,#35434a);--surface:light-dark(#f4f8f9,#20292e)}
body{margin:auto;max-width:74rem;padding:1.5rem clamp(1rem,4vw,3rem)}
nav{border-bottom:1px solid var(--line);padding-bottom:.8rem}
a{color:var(--accent);overflow-wrap:anywhere}h1,h2,h3{line-height:1.25}
h1{overflow-wrap:anywhere}small{font-size:.9rem;overflow-wrap:anywhere}
input{box-sizing:border-box;width:min(100%,36rem);font:inherit;padding:.6rem;border:1px solid var(--line);border-radius:.35rem}
details{margin:1rem 0;border:1px solid var(--line);border-radius:.4rem;padding:.65rem 1rem}
summary{cursor:pointer;font-weight:600}li{margin:.3rem 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,25rem),1fr));gap:0 1rem}
.table{overflow:auto}table{border-collapse:collapse}th,td{padding:.4rem .65rem;border:1px solid var(--line);text-align:left}
th,pre{background:var(--surface)}pre{padding:1rem;overflow:auto}img{max-width:100%;height:auto}
"""
SEARCH = r"""
const input = document.querySelector('#search');
const entries = [...document.querySelectorAll('[data-search]')];
input.addEventListener('input', () => {
  const terms = input.value.toLowerCase().trim().split(/\s+/);
  let visible = 0;
  for (const entry of entries) {
    entry.hidden = !terms.every(term => entry.dataset.search.includes(term));
    if (!entry.hidden) visible++;
  }
  document.querySelector('#count').textContent = visible + ' collections or attempts';
});
"""


def write_page(path, title, body, nav="", script=""):
    content = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src file: data:; base-uri 'none'; form-action 'none'">
<title>{escape(title)} · Benchmark Wiki</title><style>{STYLE}</style>
<body><nav>{nav or 'Autobench / Local wiki'}</nav><main><h1>{escape(title)}</h1>{body}</main>{script}</body></html>
"""
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def href(page, target):
    return quote(os.path.relpath(target, page.parent))


def link(page, target, label):
    return f'<a href="{href(page, target)}">{escape(label)}</a>'


def groups():
    for folder in sorted(ROOT.iterdir()):
        if folder.is_dir() and not folder.is_symlink() and not folder.name.startswith("."):
            if folder.name not in {"wiki", "adapters", "assets", "systemd", "__pycache__"}:
                yield "Standalone benchmarks", folder
    for section in ("reports", "campaigns", "pilot", "runs"):
        folder = ROOT / ".autobench" / section
        if section == "reports":
            yield "Autobench reference", folder
        else:
            pattern = "*/*" if section == "runs" else "*"
            for group in sorted(folder.glob(pattern)):
                if group.is_dir() and not group.is_symlink():
                    yield {"runs": "Worker attempts", "pilot": "Pilot runs", "campaigns": "Queued campaigns"}[section], group
    for folder in sorted(MODEL_LAB.glob("*")):
        if folder.is_dir() and not folder.is_symlink() and folder != ARCHIVE and folder.name not in SKIP_DIRS:
            yield "Model lab benchmarks", folder
    for folder in sorted(ARCHIVE.glob("*")):
        if folder.is_dir() and not folder.is_symlink():
            yield "Inference optimisation archive", folder


def inventory(folder):
    for directory, dirs, names in os.walk(folder):
        current = Path(directory)
        # Engine source checkouts and build trees are reproducibility inputs.
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (current / d / ".git").exists())
        for name in sorted(names):
            path = current / name
            if not path.is_symlink() and (path.suffix.lower() in DATA_SUFFIXES or
                                          path.suffix.lower() == ".md" and name not in BOOKKEEPING):
                yield path


def metadata(folder):
    try:
        summary = json.loads((folder / "summary.json").read_text())
        job = summary.get("job", {})
        release = job.get("release", {})
        profile = job.get("profile", {})
        title = " · ".join(str(value) for value in (
            release.get("label"), profile.get("workload") or profile.get("id") or profile.get("name")
        ) if value)
        date = datetime.fromtimestamp(int(folder.name) / 1e9).astimezone().strftime("%Y-%m-%d %H:%M %Z")
        details = " · ".join(str(value) for value in (date, summary.get("status"), job.get("source")) if value)
        return title or folder.name, details, str(summary.get("error") or "")
    except (OSError, ValueError, AttributeError, OverflowError):
        return folder.name, "", ""


def render_markdown(source, page, documents):
    try:
        result = subprocess.run(
            ["md2html", "--github", "--fno-html", str(source)],
            check=True, capture_output=True, text=True,
        ).stdout
    except subprocess.CalledProcessError:
        return "<p>Markdown rendering failed. Open the original file above.</p>"

    def relocate(match):
        attr, raw = match.groups()
        url = urlsplit(unescape(raw))
        if url.scheme not in {"", "https", "http", "mailto", "file"}:
            return f'{attr}=""'
        if url.scheme or url.netloc or not url.path:
            return match[0]
        target = (source.parent / unquote(url.path)).resolve()
        local_url = urlunsplit(("", "", href(page, documents.get(target, target)), url.query, url.fragment))
        return f'{attr}="{escape(local_url, quote=True)}"'

    return LINK_ATTRIBUTE.sub(relocate, result).replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")


def build(*, force=False):
    index = OUTPUT / "index.html"
    manifest_path = OUTPUT / ".render-manifest.json"
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    previous_manifest = {}
    if not force and manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text())
            if loaded.get("script_hash") == script_hash and isinstance(loaded.get("pages"), dict):
                previous_manifest = loaded["pages"]
        except (OSError, ValueError):
            previous_manifest = {}

    documents = {ROOT / "README.md": OUTPUT / "methodology.html"}
    collections = []
    collection_doc_hashes = {}
    for section, folder in groups():
        files = list(inventory(folder))
        if not files:
            continue
        try:
            key = Path("workspace") / folder.relative_to(ROOT)
        except ValueError:
            key = Path("archive") / folder.relative_to(MODEL_LAB)
        group_page = OUTPUT / "collections" / key / "index.html"
        md_relpaths = []
        for source in files:
            if source.suffix.lower() == ".md":
                rel = source.relative_to(folder)
                documents[source] = OUTPUT / "documents" / key / rel.with_suffix(".md.html")
                md_relpaths.append(str(rel))
        col_hash = hashlib.sha256("\n".join(sorted(md_relpaths)).encode()).hexdigest()[:16]
        for source in files:
            if source.suffix.lower() == ".md":
                collection_doc_hashes[source] = col_hash
        collections.append((section, folder, group_page, files))

    sections = defaultdict(list)
    document_collections = {}
    asset_count = 0
    for section, folder, page, files in collections:
        title, details, error = metadata(folder) if section == "Worker attempts" else (folder.name, "", "")
        parts = defaultdict(list)
        for source in files:
            relative = str(source.relative_to(folder))
            if source in documents or source.suffix == ".html":
                category = "Reports and notes"
                document_collections[source] = (page, title)
            elif source.name == "benchmark-metrics.json" or source.suffix.lower() in {".png", ".svg", ".webp"}:
                category = "Infographics and receipts"
            else:
                category = "Measurements and supporting files"
            parts[category].append(link(page, documents.get(source, source), relative))
        body = f"<p><small>{escape(details or str(folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder))}</small></p>"
        if error:
            body += f"<p>{escape(error)}</p>"
        for category in ("Reports and notes", "Infographics and receipts", "Measurements and supporting files"):
            if items := parts[category]:
                collapsed = "" if category == "Measurements and supporting files" else " open"
                body += (f"<details{collapsed}><summary>{category} ({len(items)})</summary><ul>"
                         + "".join(f"<li>{item}</li>" for item in items) + "</ul></details>")
        write_page(page, title, body, link(page, index, "Benchmark Wiki"))
        search = " ".join([title, details, str(folder), *(str(path.relative_to(folder)) for path in files)]).lower()
        card = link(index, page, title) + f"<br><small>{escape(details or folder.name)} · {len(files)} files</small>"
        sections[section].append((folder.name, f'<li data-search="{escape(search, quote=True)}">{card}</li>'))
        asset_count += len(files)

    new_manifest = {}
    rendered_count = 0
    cached_count = 0
    for source, page in documents.items():
        title = "Benchmark methodology" if source == ROOT / "README.md" else f"{source.parent.name} / {source.name}"
        nav = link(page, index, "Benchmark Wiki")
        if source in document_collections:
            collection, label = document_collections[source]
            nav += " / " + link(page, collection, label)
        try:
            stat = source.stat()
            stamp = [stat.st_mtime_ns, stat.st_size, title, nav, collection_doc_hashes.get(source, "")]
        except OSError:
            stamp = None
        page_key = str(page.relative_to(OUTPUT))
        if not force and stamp is not None and page.is_file() and previous_manifest.get(page_key) == stamp:
            cached_count += 1
        else:
            body = f"<p>{link(page, source, 'Original Markdown')}</p>" + render_markdown(source, page, documents)
            write_page(page, title, body, nav)
            rendered_count += 1
        if stamp is not None:
            new_manifest[page_key] = stamp

    overview = ROOT / ".autobench/reports/engine-model-report.html"
    charts = f"<p>{link(index, overview, 'Engine and model comparison charts')}</p>" if overview.is_file() else ""
    body = (
        f"<p><span id='count'>{len(collections)} collections or attempts</span> · "
        f"{asset_count:,} source files · {link(index, documents[ROOT / 'README.md'], 'Benchmark methodology')} · "
        f"{link(index, ROOT / 'sources.toml', 'Source and profile registry')}</p>"
        f"{charts}"
        '<label for="search">Find a benchmark</label><br>'
        '<input id="search" type="search" placeholder="Model, engine, campaign, status, or file">'
        '<div class="grid">'
    )
    for section in ("Standalone benchmarks", "Worker attempts", "Inference optimisation archive",
                    "Model lab benchmarks", "Pilot runs", "Queued campaigns", "Autobench reference"):
        entries = sections[section]
        if entries:
            if section == "Worker attempts":
                entries = sorted(entries, reverse=True)
            body += f"<section><h2>{section}</h2><ul>{''.join(entry for _, entry in entries)}</ul></section>"
    write_page(index, "Benchmark Wiki", body + "</div>", script=f"<script>{SEARCH}</script>")
    current_pages = set(documents.values()) | {page for _, _, page, _ in collections}
    for subdirectory in ("collections", "documents"):
        for page in (OUTPUT / subdirectory).rglob("*.html"):
            if page not in current_pages:
                page.unlink()
    manifest_payload = json.dumps({"script_hash": script_hash, "pages": new_manifest}, sort_keys=True) + "\n"
    if not manifest_path.exists() or manifest_path.read_text() != manifest_payload:
        with NamedTemporaryFile(dir=manifest_path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
            tmp.write(manifest_payload)
        Path(tmp.name).replace(manifest_path)
    print(f"Indexed {len(collections)} collections and {asset_count} files "
          f"({len(documents)} Markdown pages: {rendered_count} rendered, {cached_count} cached).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-render all Markdown pages")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(force=args.force)


if __name__ == "__main__":
    main()
