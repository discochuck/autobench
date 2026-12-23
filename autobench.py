"""Discover local upstreams, watch releases, and dispatch pinned Labflow jobs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
from autobench_stats import ALL_VALID_VERDICTS
from harness.screen import evaluate_run
from harness.native_build import prepare_native
from benchmark_card import save_card, worker_metrics
from harness.compat import (
    acquire_file_lock,
    default_user_dirs,
    popen_isolated_kwargs,
    terminate_process_tree,
)
from harness.environment import collect_environment as _collect_environment, detect_platform
from harness.history import ProfileHistory
from harness.lease import (
    LocalLease,
    check_capacity,
    build_labflow_command,
    detect_labflow,
    query_labflow_recovery,
    recover_local,
)
from harness.reporting import HonestyViolationError, write_verdict_bundle

AUTOBENCH_VERSION = '0.2.0'
SCHEMA_VERSION = 2

URL = re.compile(r'(?:https?://|git@)(github\.com|huggingface\.co)[:/]([\w.-]+)/([\w.-]+)')
SHA = re.compile(r'[a-f0-9]{40}')
SKIP = {'.git', '.autobench', 'node_modules', '.venv', '__pycache__', 'build', 'blobs'}
TEXT = {'.md', '.json', '.toml', '.sh', '.yaml', '.yml', '.txt', '.log'}
NON_REPO_OWNERS = {
    'api', 'settings', 'topics', 'orgs', 'users', 'spaces', 'datasets', 'docs',
    'collections', 'login', 'join', 'features', 'marketplace', 'pricing', 'about', 'blog',
}
HF = 'https://huggingface.co/api'
GH = 'https://api.github.com'


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        redirected = super().redirect_request(request, response, code, message, headers, url)
        if redirected and redirected.host != request.host:
            redirected.remove_header('Authorization')
        return redirected


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_name(f'{path.name}.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def _cached_file_sha256(state, path):
    """Return SHA-256 for path, reusing state/hash-cache.json when (size, mtime_ns) match."""
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    cache_path = Path(state) / 'hash-cache.json'
    cache = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text())
            if isinstance(loaded, dict):
                cache = loaded
        except (OSError, ValueError):
            cache = {}
    key = str(resolved)
    entry = cache.get(key)
    if (isinstance(entry, dict) and entry.get('size') == stat.st_size
            and entry.get('mtime_ns') == stat.st_mtime_ns
            and isinstance(entry.get('sha256'), str)):
        return entry['sha256']
    with resolved.open('rb') as handle:
        digest_hex = hashlib.file_digest(handle, 'sha256').hexdigest()
    cache[key] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': digest_hex}
    try:
        write(cache_path, cache)
    except OSError:
        pass
    return digest_hex


def _default_paths():
    """Use repo-relative config/state inside a git checkout, OS user dirs when installed."""
    here = Path(__file__).resolve().parent
    if (here / '.git').exists() or (here / 'sources.toml').is_file():
        return here / 'sources.toml', here / '.autobench'
    cfg_dir, state_dir = default_user_dirs('autobench')
    return cfg_dir / 'sources.toml', state_dir


def _resolve_argv(argv, base_dir):
    pkg_dir = Path(__file__).resolve().parent
    resolved = []
    for token in argv:
        if (isinstance(token, str) and '/' in token
                and not token.startswith('/') and not token.startswith('~')):
            for root in (base_dir, pkg_dir):
                candidate = (root / token).resolve()
                if candidate.exists():
                    resolved.append(str(candidate))
                    break
            else:
                resolved.append(token)
            continue
        resolved.append(token)
    return resolved


def _deep_merge_dict(base, override):
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def _apply_local_overlay(config, overlay):
    merged = dict(config)
    for key, val in overlay.items():
        if key == 'profiles':
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], val)
        else:
            merged[key] = val
    prof_overrides = overlay.get('profiles')
    if isinstance(prof_overrides, dict):
        updated_profiles = []
        for raw in merged.get('profiles', []):
            pid = raw.get('profile_id')
            if pid and isinstance(prof_overrides.get(pid), dict):
                updated_profiles.append(_deep_merge_dict(raw, prof_overrides[pid]))
            else:
                updated_profiles.append(dict(raw))
        merged['profiles'] = updated_profiles
    return merged


def load_config(path):
    """Load sources.toml or profiles.toml (+ optional local-paths.toml overlay)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file() and path.name == 'sources.toml':
        fallback = path.parent / 'profiles.toml'
        if fallback.is_file():
            path = fallback
    config = tomllib.loads(path.read_text())
    local_ref = config.get('local_paths')
    overlay_path = None
    if isinstance(local_ref, str) and local_ref.strip():
        cand = Path(local_ref).expanduser()
        overlay_path = cand if cand.is_absolute() else (path.parent / cand)
    elif path.name == 'profiles.toml':
        cand = path.parent / 'local-paths.toml'
        if cand.is_file():
            overlay_path = cand
    if overlay_path and overlay_path.is_file():
        overlay = tomllib.loads(overlay_path.read_text())
        config = _apply_local_overlay(config, overlay)
    defaults = config.get('defaults', {})
    default_model = config.get('default_model', {})
    base_dir = path.parent
    expanded = []
    for raw in config.get('profiles', []):
        profile = {}
        if template := raw.get('template'):
            if template not in defaults:
                raise ValueError(f'Unknown profile template {template!r}')
            profile = _deep_merge_dict(profile, defaults[template])
        profile = _deep_merge_dict(profile, {k: v for k, v in raw.items() if k != 'template'})
        if default_model and not profile.get('model_file'):
            if 'fixture' not in profile and default_model.get('fixture'):
                profile['fixture'] = default_model['fixture']
            if isinstance(profile.get('baseline'), dict) and default_model.get('sha256'):
                profile['baseline'] = dict(profile['baseline'])
                profile['baseline'].setdefault('model_sha256', default_model['sha256'])
        if 'source' not in profile and profile.get('watch'):
            profile['source'] = re.escape(profile['watch'])
        for field in ('prepare', 'command'):
            if isinstance(profile.get(field), list):
                profile[field] = _resolve_argv(profile[field], base_dir)
        expanded.append(profile)
    config['profiles'] = expanded
    return config


def load_suite(name, base_dir=None):
    """Load a declarative benchmark suite from suites/<name>.toml."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent
    path = Path(name) if Path(name).suffix == '.toml' else (root / 'suites' / f'{name}.toml')
    if not path.is_file():
        raise FileNotFoundError(f'Unknown benchmark suite {name!r} ({path})')
    return tomllib.loads(path.read_text())


def validate_config(config):
    """Return a list of schema/path errors across configured profiles."""
    errors = []
    for index, profile in enumerate(config.get('profiles', []), 1):
        label = profile.get('watch') or profile.get('source') or f'profile #{index}'
        src = profile.get('source')
        if not src:
            errors.append(f'{label}: missing source/watch')
        else:
            try:
                re.compile(src)
            except re.error as err:
                errors.append(f'{label}: invalid source regex ({err})')
        if not profile.get('command'):
            continue
        baseline = profile.get('baseline')
        if not isinstance(baseline, dict) or not SHA.fullmatch(str(baseline.get('revision', ''))):
            errors.append(f'{label}: runnable profile requires 40-char baseline.revision')
        for field in ('prepare', 'command'):
            argv = profile.get(field)
            if not argv:
                continue
            if not isinstance(argv, list):
                errors.append(f'{label}: {field} must be a list')
                continue
            for token in argv:
                if isinstance(token, str) and (token.startswith('/') or token.endswith(('.py', '.sh'))):
                    if not Path(token).exists():
                        errors.append(f'{label}: {field} path missing: {token}')
        if any('gguf-model.py' in str(t) for t in profile.get('command', [])):
            if not (profile.get('image') or (isinstance(baseline, dict) and baseline.get('image'))):
                errors.append(f'{label}: gguf-model profile requires image or baseline.image')
            if 'gpu_layers' not in profile:
                errors.append(f'{label}: gguf-model profile requires gpu_layers')
        if profile.get('model_file') and not int(profile.get('max_model_bytes', 0)) > 0:
            errors.append(f'{label}: model_file requires positive max_model_bytes')
        if fixture := profile.get('fixture'):
            if not Path(fixture).expanduser().exists():
                errors.append(f'{label}: fixture missing: {fixture}')
        if backend := profile.get('backend'):
            if str(backend).lower() not in {'rocm', 'cuda', 'vulkan', 'metal'}:
                errors.append(f'{label}: unsupported backend {backend!r}')
        for suite_name in profile.get('suites', []):
            try:
                load_suite(suite_name)
            except (OSError, ValueError) as err:
                errors.append(f'{label}: invalid suite {suite_name!r} ({err})')
    return errors


def discover(config):
    sources = {}
    used_paths = set()
    unresolved = []

    def add(host, repo, evidence, **details):
        repo = repo.removesuffix('.git')
        parts = repo.split('/')
        if (not re.fullmatch(r'[\w.-]+/[\w.-]+', repo)
                or any(part in {'.', '..'} for part in parts)
                or parts[0].casefold() in NON_REPO_OWNERS):
            return
        key = host + '/' + repo
        if host == 'github.com':
            key = key.lower()
        row = sources.setdefault(key, {'host': host, 'repo': repo, 'evidence': []})
        item = {'path': str(evidence), **details}
        if item not in row['evidence']:
            row['evidence'].append(item)

    scan_documents = bool(config.get('scan_documents', False))
    for root in config.get('roots', []):
        for directory, dirs, files in os.walk(Path(root).expanduser()):
            path = Path(directory)
            if '.git' in dirs or '.git' in files:
                remotes = subprocess.run(
                    ['git', '-C', directory, 'config', '--get-regexp', r'^remote\..*\.url$'],
                    capture_output=True, text=True, check=False,
                )
                head = subprocess.run(
                    ['git', '-C', directory, 'rev-parse', 'HEAD'],
                    capture_output=True, text=True, check=False,
                )
                revision = head.stdout.strip()
                for host, owner, repo in URL.findall(remotes.stdout):
                    add(host, f'{owner}/{repo}', path, revision=revision or None)
            dirs[:] = sorted(d for d in dirs if d not in SKIP)
            for name in sorted(files):
                file = path / name
                if file.suffix.lower() in {'.gguf', '.safetensors'}:
                    unresolved.append(str(file))
                is_inventory = name == 'inventory.json'
                if not is_inventory and (
                    not scan_documents or (file.suffix.lower() not in TEXT and name != 'Dockerfile')
                ):
                    continue
                if file.is_symlink():
                    continue
                try:
                    if file.stat().st_size > 2_000_000:
                        continue
                    content = file.read_text(errors='replace')
                except OSError:
                    continue
                if scan_documents:
                    for host, owner, repo in set(URL.findall(content)):
                        add(host, f'{owner}/{repo}', file)
                if is_inventory:
                    try:
                        data = json.loads(content)
                    except ValueError:
                        continue
                    for model in data.get('models', []) if isinstance(data, dict) else []:
                        if not isinstance(model, dict):
                            continue
                        pin = model.get('source') or {}
                        if isinstance(pin, dict) and pin.get('repo'):
                            add('huggingface.co', pin['repo'], file,
                                artifact=model.get('path'), pin=pin)
                            used_paths.add(model.get('path'))

    cache = Path(os.environ.get('HF_HUB_CACHE') or config['hf_cache']).expanduser()
    for cached in sorted(cache.glob('models--*--*')):
        _, owner, repo = cached.name.split('--', 2)
        for revision in sorted((cached / 'snapshots').glob('*')):
            if SHA.fullmatch(revision.name) and any(
                file.is_file() for file in revision.rglob('*')
            ):
                add('huggingface.co', f'{owner}/{repo}', cached, revision=revision.name)

    return {'sources': dict(sorted(sources.items())),
            'unresolved_artifacts': sorted(set(unresolved) - used_paths)}


def api(url, *, pages=False):
    host = url.split('/')[2]
    token = os.environ.get('GH_TOKEN') if host == 'api.github.com' else os.environ.get('HF_TOKEN')
    headers = {'User-Agent': 'autobench/1', 'Accept': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    rows = []
    while url:
        with urlopen(Request(url, headers=headers), timeout=20) as response:
            data = json.load(response)
            if not pages:
                return data
            rows.extend(data)
            link = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get('Link', ''))
            url = link.group(1) if link else None
            if url and not url.startswith(f'https://{host}/'):
                raise ValueError('Unexpected pagination host')
    return rows


def candidates(source, known=None):
    repo = quote(source['repo'], safe='/')
    if source['host'] == 'github.com':
        if source.get('channel') == 'git_branch':
            branch = source['branch']
            ref = 'refs/heads/' + branch
            line = subprocess.check_output(
                ['git', 'ls-remote', '--exit-code', f'https://github.com/{repo}.git', ref],
                text=True, timeout=20,
            )
            revision, found = line.strip().split()
            if found != ref or not SHA.fullmatch(revision):
                raise ValueError(f'Unexpected ref for {repo}/{branch}')
            yield {'revision': revision, 'label': f'{branch}-{revision[:12]}',
                   'url': f'https://github.com/{repo}/tree/{revision}'}
            return
        if source.get('channel') == 'stable_git_tag':
            lines = subprocess.check_output(
                ['git', 'ls-remote', '--tags', '--sort=-version:refname',
                 f'https://github.com/{repo}.git'], text=True, timeout=20,
            )
            refs = {name: revision for revision, name in map(str.split, lines.splitlines())}
            pattern = source.get('tag_pattern', r'v?\d+\.\d+\.\d+')
            matched = False
            for name, revision in refs.items():
                if re.fullmatch('refs/tags/' + pattern, name):
                    tag = name.removeprefix('refs/tags/')
                    commit = refs.get(name + '^{}', revision)
                    matched = True
                    yield {'revision': commit, 'label': tag,
                           'url': f'https://github.com/{repo}/releases/tag/{tag}'}
                    break
            if refs and not matched:
                raise ValueError(
                    f'No tags in {repo} matched tag_pattern {pattern!r} ({len(refs)} refs checked)'
                )
            return
        releases = api(f'{GH}/repos/{repo}/releases?per_page=5')
        if source.get('channel') == 'tags' or not releases:
            for tag in api(f'{GH}/repos/{repo}/tags?per_page=30'):
                revision = tag['commit']['sha']
                yield {'revision': revision, 'label': tag['name'],
                       'url': f'https://github.com/{repo}/tree/{revision}'}
            return
        known = known or {}
        stable = (release for release in releases if not release['draft'] and not release['prerelease'])
        for index, release in enumerate(stable):
            tag = quote(release['tag_name'], safe='')
            release_key = f'{release["id"]}:{release.get("updated_at")}'
            commit = known.get(release_key) if index or release.get('immutable') else None
            if not commit:
                commit = api(f'{GH}/repos/{repo}/commits/{tag}')['sha']
            yield {'revision': commit, 'label': release['tag_name'],
                   'url': release['html_url'], 'published': release['published_at'],
                   'release_key': release_key}
    else:
        branch = source.get('branch')
        endpoint = f'{HF}/models/{repo}'
        if branch:
            endpoint += f'/revision/{quote(branch, safe="")}'
        model = api(endpoint + '?blobs=true')
        files = []
        artifact_files = set(source.get('artifact_files', []))
        for item in model['siblings']:
            name = item['rfilename']
            wanted = name.lower().endswith(('.gguf', '.safetensors', '.model', '.tiktoken'))
            wanted |= Path(name).name in {'config.json', 'generation_config.json', 'tokenizer.json',
                                         'tokenizer_config.json', 'special_tokens_map.json',
                                         'model.safetensors.index.json', 'chat_template.jinja'}
            included = name in artifact_files if artifact_files else wanted
            if included:
                files.append({'name': name, 'size': item.get('size'),
                              'hash': (item.get('lfs') or {}).get('sha256') or item.get('blobId')})
        weights = any(
            item['name'].lower().endswith(('.gguf', '.safetensors'))
            and Path(item['name']).name != 'cal_trace.safetensors' for item in files
        )
        complete = artifact_files <= {item['name'] for item in files} if artifact_files else weights
        if complete:
            yield {'revision': model['sha'], 'label': model['sha'][:12],
                   'url': f'https://huggingface.co/{repo}/tree/{model["sha"]}',
                   'files': sorted(files, key=lambda row: row['name'])}


def open_db(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript("""
        CREATE TABLE IF NOT EXISTS releases (
            source TEXT, identity TEXT, payload TEXT, PRIMARY KEY(source, identity)
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, payload TEXT, state TEXT, updated REAL
        );
        CREATE TABLE IF NOT EXISTS polls (
            source TEXT PRIMARY KEY, updated REAL, retry_after REAL, error TEXT
        );
        CREATE TABLE IF NOT EXISTS publishers (
            source TEXT PRIMARY KEY
        );
    """)
    return db


def _semver_matches_track(label, track):
    if not track or track in {'release', 'commits', 'builds'}:
        return True
    match = re.search(r'(?:^|[^0-9])v?(\d+)\.(\d+)(?:\.(\d+))?', str(label or ''))
    if not match:
        return True
    minor = int(match.group(2))
    patch = int(match.group(3) or 0)
    if track == 'minor':
        return patch == 0
    if track == 'major':
        return minor == 0 and patch == 0
    return True


def observe(db, key, releases, config):
    with db:
        first = not db.execute('SELECT 1 FROM releases WHERE source = ?', (key,)).fetchone()
        for index, release in enumerate(releases):
            if 'files' in release and all(item['hash'] for item in release['files']):
                identity = digest(release['files'])
            else:
                identity = digest([release['revision'], release['label']])
            db.execute('INSERT OR IGNORE INTO releases VALUES (?, ?, ?)',
                       (key, identity, json.dumps(release)))
            if index > 0 and (first or db.execute('SELECT changes()').fetchone()[0] == 0):
                continue
            for profile in config.get('profiles', []):
                if not profile.get('command') or not re.fullmatch(profile['source'], key):
                    continue
                if not _semver_matches_track(release.get('label'), profile.get('track', 'release')):
                    continue
                baseline = profile['baseline']
                if release['revision'] == baseline['revision']:
                    continue
                if profile.get('model_file') and baseline.get('sha256'):
                    weights = [item for item in release.get('files', [])
                               if re.fullmatch(profile['model_file'], item['name'])]
                    if len(weights) == 1 and weights[0]['hash'] == baseline['sha256']:
                        continue
                if not SHA.fullmatch(release['revision']):
                    raise ValueError(f'Unpinned candidate for {key}')
                job = {'source': key, 'release': release, 'profile': profile}
                job_id = digest([key, identity, profile])
                db.execute('INSERT OR IGNORE INTO jobs VALUES (?, ?, ?, ?)',
                           (job_id, json.dumps(job), 'queued', time.time()))
                inserted = db.execute('SELECT changes()').fetchone()[0] > 0
                if inserted and profile.get('latest_only', config.get('latest_only', False)):
                    for old_id, old_payload in db.execute(
                        "SELECT id, payload FROM jobs WHERE state IN ('queued', 'deferred') AND id != ?",
                        (job_id,),
                    ).fetchall():
                        old_job = json.loads(old_payload)
                        old_is_baseline = (
                            old_job.get('release', {}).get('revision')
                            == old_job.get('profile', {}).get('baseline', {}).get('revision')
                        )
                        if (not old_is_baseline
                                and _profile_supersession_key(old_job.get('source'), old_job.get('profile'))
                                == _profile_supersession_key(key, profile)):
                            db.execute("UPDATE jobs SET state='skipped', updated=? WHERE id=?",
                                       (time.time(), old_id))


def _profile_supersession_key(job_source, profile):
    """Stable per-profile isolation key for latest_only supersession and bisect."""
    profile = profile or {}
    if pid := profile.get('profile_id'):
        return (job_source, 'profile_id', str(pid))
    return (
        job_source,
        'legacy',
        tuple(profile.get('command') or ()),
        str(profile.get('fixture') or profile.get('model_file') or ''),
        profile.get('context_size'),
    )


def _select_runnable_profile(config, query):
    """Select one runnable profile by exact profile_id first, then unambiguous watch/source match."""
    runnable = [p for p in config.get('profiles', []) if p.get('command')]
    q = str(query).casefold()
    exact = [p for p in runnable if str(p.get('profile_id') or '').casefold() == q]
    if len(exact) == 1:
        return exact[0]
    matches = [
        p for p in runnable
        if q in str(p.get('profile_id') or '').casefold()
        or q in (p.get('watch') or p['source']).casefold()
    ]
    if not matches:
        raise SystemExit(f'No runnable profile matches {query!r}')
    if len(matches) > 1:
        names = ', '.join(
            p.get('profile_id') or p.get('watch') or p['source']
            for p in matches
        )
        raise SystemExit(f'Multiple profiles match {query!r}: {names}')
    return matches[0]


def poll(db, config, inventory):
    poll_pending = config.get('poll_pending', True)
    poll_unprofiled = config.get('poll_unprofiled', True)
    profiles = config.get('profiles', [])
    active_profiles = [p for p in profiles if poll_pending or p.get('command')]
    sources = {
        key: source for key, source in inventory['sources'].items()
        if (poll_unprofiled and any(item.get('revision') or item.get('pin') for item in source['evidence']))
        or any(re.fullmatch(profile['source'], key) for profile in active_profiles)
    }
    for profile in active_profiles:
        key = profile.get('watch')
        if key is None:
            continue
        host, repo = key.split('/', 1)
        if host not in {'github.com', 'huggingface.co'}:
            continue
        # Preserve provenance on case-only redirects from an older inventory.
        original = next((name for name in sources if name.casefold() == key.casefold()), key)
        source = sources.pop(original, {})
        sources[key] = {**source, 'host': host, 'repo': repo}
        if branch := profile.get('branch'):
            sources[key]['branch'] = branch
        if profile.get('track') == 'commits' and host == 'github.com':
            sources[key]['channel'] = 'git_branch'
            sources[key].setdefault('branch', 'main')
        if profile.get('track') == 'builds' and host == 'github.com':
            sources[key]['channel'] = 'stable_git_tag'
            sources[key].setdefault('tag_pattern', r'b\d+')
        if pattern := profile.get('tag_pattern'):
            sources[key]['tag_pattern'] = pattern
        if files := profile.get('artifact_files'):
            sources[key]['artifact_files'] = files
    errors = {}
    throttled_hosts = set()
    throttle_lock = threading.Lock()
    pub_watch = config.get('publisher_watch', False)
    if pub_watch:
        if isinstance(pub_watch, list):
            owners = set()
            for entry in pub_watch:
                if '/' in entry:
                    host, owner = entry.split('/', 1)
                    if host in {'github.com', 'huggingface.co'} and owner:
                        owners.add((host, owner.strip('/')))
        else:
            owners = {(row['host'], row['repo'].split('/')[0]) for row in sources.values()
                      if any('pin' in item or 'revision' in item for item in row.get('evidence', [])) or 'evidence' not in row}
        for host, owner in sorted(owners):
            if host in throttled_hosts:
                continue
            publisher_key = f'{host}/{owner}/*'
            receipt = db.execute('SELECT updated FROM polls WHERE source = ?', (publisher_key,)).fetchone()
            if receipt and receipt[0] > time.time() - 86400:
                continue
            key = f'{host}/{owner}/*'
            try:
                if host == 'huggingface.co':
                    query = urlencode({'author': owner, 'sort': 'lastModified',
                                       'direction': -1, 'limit': 100})
                    repos = api(f'{HF}/models?{query}')
                    names = [row['id'] for row in repos
                             if row['id'].split('/')[0].casefold() == owner.casefold()]
                else:
                    repos = api(f'{GH}/users/{quote(owner)}/repos?per_page=100', pages=True)
                    names = [row['full_name'] for row in repos if not row['fork']]
                names = [name for name in names
                         if name.split('/')[0].casefold() == owner.casefold()]
                with db:
                    db.executemany('INSERT OR IGNORE INTO publishers VALUES (?)',
                                   [(f'{host}/{name}',) for name in names])
            except (OSError, ValueError, KeyError) as error:
                errors[key] = str(error)
                if isinstance(error, HTTPError) and (
                    error.code == 429 or error.headers.get('X-RateLimit-Remaining') == '0'
                ):
                    throttled_hosts.add(host)
            else:
                with db:
                    db.execute('INSERT OR REPLACE INTO polls VALUES (?, ?, ?, ?)',
                               (key, time.time(), 0, None))
        for (key,) in db.execute('SELECT source FROM publishers'):
            if any(re.fullmatch(profile['source'], key) for profile in active_profiles):
                host, repo = key.split('/', 1)
                sources.setdefault(key, {'host': host, 'repo': repo})

    for key, channel in config.get('channels', {}).items():
        if key in sources:
            sources[key] = {**sources[key], 'channel': channel}
    poll_rows = {row[0]: (row[1], row[2]) for row in db.execute('SELECT source, updated, retry_after FROM polls')}
    now = time.time()
    work = []
    for key in sorted(sources, key=lambda key: poll_rows.get(key, (0, 0))[0]):
        source = sources[key]
        retry_after = poll_rows.get(key, (0, 0))[1] or 0
        if retry_after > now and source.get('channel') not in {'stable_git_tag', 'git_branch'}:
            continue
        previous = (json.loads(row[0]) for row in db.execute(
            'SELECT payload FROM releases WHERE source = ?', (key,)))
        known = {row['release_key']: row['revision'] for row in previous if 'release_key' in row}
        work.append((key, source, known))

    def fetch_one(item):
        key, source, known = item
        git_channel = source.get('channel') in {'stable_git_tag', 'git_branch'}
        with throttle_lock:
            if source['host'] in throttled_hosts and not git_channel:
                return key, None, None, 0, True
        try:
            return key, list(candidates(source, known)), None, 0, False
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            retry = time.time() + 1800
            if isinstance(error, HTTPError):
                reset = error.headers.get('X-RateLimit-Reset', '')
                header_retry = error.headers.get('Retry-After', '')
                if reset.isdigit() and error.code in {403, 429}:
                    retry = max(retry, int(reset))
                if header_retry.isdigit():
                    retry = max(retry, time.time() + int(header_retry))
                if error.code == 429 or error.headers.get('X-RateLimit-Remaining') == '0':
                    with throttle_lock:
                        throttled_hosts.add(source['host'])
            return key, None, str(error), retry, False

    max_workers = max(1, min(int(config.get('poll_workers', 6)), len(work))) if work else 1
    if max_workers == 1:
        results = [fetch_one(item) for item in work]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for future in as_completed(pool.submit(fetch_one, item) for item in work):
                results.append(future.result())

    for key, found, error_message, retry_after, skipped in results:
        if skipped:
            continue
        if error_message is not None:
            errors[key] = error_message
        else:
            observe(db, key, found, config)
        with db:
            db.execute('INSERT OR REPLACE INTO polls VALUES (?, ?, ?, ?)',
                       (key, time.time(), retry_after, error_message))
    return errors


def _find_local_weight(job, expected_size, checksum, state=None):
    """Reuse an already-present local GGUF with matching byte size and SHA-256."""
    candidates_paths = []
    local_pin = job.get('profile', {}).get('baseline', {}).get('local_path')
    if local_pin:
        candidates_paths.append(Path(local_pin).expanduser())
    search_dirs = job.get('profile', {}).get('artifact_search_dirs', [])
    for raw_dir in search_dirs:
        directory = Path(raw_dir).expanduser()
        if directory.is_dir():
            candidates_paths.extend(directory.rglob('*.gguf'))
    seen = set()
    for path in candidates_paths:
        try:
            resolved = path.resolve(strict=True)
            if resolved in seen or not resolved.is_file() or resolved.stat().st_size != expected_size:
                continue
            seen.add(resolved)
            if state is not None:
                actual = _cached_file_sha256(state, resolved)
            else:
                with resolved.open('rb') as handle:
                    actual = hashlib.file_digest(handle, 'sha256').hexdigest()
            if actual == checksum:
                return resolved
        except OSError:
            continue
    return None


def stage_model(state, job):
    """Fetch one configured GGUF into a checksum-addressed cache with HTTP Range resume."""
    pattern = job['profile'].get('model_file')
    if pattern is None:
        return None
    matches = [item for item in job['release'].get('files', [])
               if re.fullmatch(pattern, item['name']) and item['name'].endswith('.gguf')]
    if len(matches) != 1:
        raise ValueError('Model file must match exactly one GGUF')
    item = matches[0]
    checksum = item['hash'] or ''
    if not re.fullmatch(r'[a-f0-9]{64}', checksum) or not isinstance(item['size'], int):
        raise ValueError('Model requires an upstream SHA-256 and file size')
    cache = state / 'artifacts'
    cache.mkdir(exist_ok=True)
    target = cache / (checksum + '.gguf')
    if target.exists():
        if _cached_file_sha256(state, target) == checksum:
            if not target.is_symlink():
                try:
                    target.touch()
                except OSError:
                    pass
            return str(target)
        target.unlink()
    if existing := _find_local_weight(job, item['size'], checksum, state=state):
        target.symlink_to(existing)
        return str(target)
    limit = int(job['profile']['max_model_bytes'])
    downloaded = target.with_suffix('.part')
    resume_offset = 0
    if downloaded.is_file():
        part_size = downloaded.stat().st_size
        if 0 < part_size < item['size']:
            resume_offset = part_size
        else:
            downloaded.unlink(missing_ok=True)
    remaining = item['size'] - resume_offset
    if not 0 < item['size'] <= limit or shutil.disk_usage(cache).free < remaining + 2**31:
        raise ValueError('Model exceeds the profile size or available disk budget')
    host, repo = job['source'].split('/', 1)
    if host != 'huggingface.co':
        raise ValueError('GGUF staging requires a Hugging Face source')
    revision = job['release']['revision']
    filename = quote(item['name'], safe='/')
    url = f'https://huggingface.co/{quote(repo, safe="/")}/resolve/{revision}/{filename}'
    headers = {'User-Agent': 'autobench/1'}
    if resume_offset:
        headers['Range'] = f'bytes={resume_offset}-'
    request = Request(url, headers=headers)
    token = os.environ.get('HF_TOKEN')
    if token:
        request.add_unredirected_header('Authorization', 'Bearer ' + token)
    deadline = time.monotonic() + 3600
    try:
        with build_opener(SafeRedirect()).open(request, timeout=60) as response:
            status = getattr(response, 'status', 200)
            resuming = bool(resume_offset and status == 206)
            mode = 'ab' if resuming else 'wb'
            total = resume_offset if resuming else 0
            with downloaded.open(mode) as out:
                while chunk := response.read(2**20):
                    total += len(chunk)
                    if total > item['size'] or time.monotonic() > deadline:
                        downloaded.unlink(missing_ok=True)
                        raise ValueError('Download exceeded expected size or time budget')
                    out.write(chunk)
        with downloaded.open('rb') as handle:
            actual_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
        if downloaded.stat().st_size != item['size'] or actual_hash != checksum:
            downloaded.unlink(missing_ok=True)
            raise ValueError('Downloaded model differs from upstream size or SHA-256')
        downloaded.replace(target)
    except ValueError:
        raise
    # Transient OSError/network drops leave .part intact for Range resume on the next attempt.
    return str(target)


def _gpu_key(gpu=None):
    val = (str(gpu) if gpu is not None else '').strip()
    return val or 'default'


def _resolve_lease_mode(profile):
    setting = profile.get('use_labflow', 'auto')
    if isinstance(setting, bool):
        if setting:
            return True, None
        return False, 'use_labflow=false'
    ok, info = detect_labflow()
    if ok:
        return True, None
    return False, str(info)


def _should_use_labflow(profile):
    use_lf, _ = _resolve_lease_mode(profile)
    return use_lf


def labflow_recovery_pending(gpu=None):
    return query_labflow_recovery(gpu=gpu)


def _make_local_lease(state, gpu, *, pause_server=False, router_container=None):
    return LocalLease(state, gpu=gpu, pause_server=pause_server, router_container=router_container)


def _run_managed(argv, *, stdout=None, stderr=None, env=None, timeout=None, grace=30.0):
    """Run a child command in an isolated process group with cross-platform TERM -> grace -> KILL."""
    proc = subprocess.Popen(
        argv,
        stdout=stdout,
        stderr=stderr,
        env=env,
        **popen_isolated_kwargs(),
    )
    try:
        rc = proc.wait(timeout=timeout)
    except BaseException:
        terminate_process_tree(proc, grace=grace)
        raise
    if rc != 0:
        raise subprocess.CalledProcessError(rc, argv)
    return rc


def _build_freeze_contract(job, run_dir):
    """Build a stable Labflow freeze contract (no run-directory paths in settings)."""
    profile = job.get('profile', {})
    repo_root = Path(__file__).resolve().parent
    inputs = []
    for field in ('prepare', 'command'):
        for tok in profile.get(field) or []:
            p = Path(str(tok))
            if p.is_file():
                inputs.append(str(p.resolve()))
    harness_dir = repo_root / 'harness'
    if harness_dir.is_dir():
        for py in sorted(harness_dir.glob('*.py')):
            if py.is_file():
                inputs.append(str(py.resolve()))
    suite_hashes = {}
    for suite_name in profile.get('suites', []):
        try:
            sp = Path(suite_name) if Path(suite_name).suffix == '.toml' else (repo_root / 'suites' / f'{suite_name}.toml')
            if sp.is_file():
                inputs.append(str(sp.resolve()))
                suite_hashes[suite_name] = hashlib.sha256(sp.read_bytes()).hexdigest()
        except OSError:
            pass
    stable_job = {
        'source': job.get('source'),
        'release': job.get('release'),
        'profile': profile,
    }
    baseline = profile.get('baseline') or {}
    model_sha = baseline.get('model_sha256') or baseline.get('sha256')
    spec = {
        'settings': {
            'job_content_sha256': digest(stable_job),
            'model_sha256': model_sha,
            'suite_hashes': suite_hashes,
        },
        'inputs': sorted(set(inputs)),
    }
    contract_path = Path(run_dir) / 'freeze-contract.json'
    write(contract_path, spec)
    return contract_path


def _report_cards(run, summary):
    links = []
    errors = []
    try:
        receipt = run / 'benchmark-metrics.json'
        card = json.loads(receipt.read_text()) if receipt.exists() else worker_metrics(run, summary)
        cards = [('Overview', run, card)]
        if sum(len(section['rows']) for section in card['sections']) > 16:
            overview = []
            for index, section in enumerate(card['sections'], 1):
                rows = section['rows']
                overview.append(dict(section, rows=rows[-1:]))
                if len(rows) > 1:
                    detail = dict(card, sections=[section], sources=['../../' + x for x in card['sources']])
                    cards.append((section['title'], run / 'cards' / str(index), detail))
            cards[0] = ('Overview', run, dict(card, sections=overview,
                description=card['description'] + ' · longest input per metric'))
        for title, folder, data in cards:
            try:
                save_card(folder, data)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                errors.append(f'{title}: {exc}')
            for label, filename in [('PNG', 'benchmark.png'), ('SVG', 'benchmark.svg'),
                                    ('numeric receipt', 'benchmark-metrics.json')]:
                path = folder / filename
                if path.is_file():
                    links.append(f'[{title} {label}]({path.relative_to(run).as_posix()})')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    if errors:
        summary['report_errors'] = errors
        write(run / 'summary.json', summary)
        for error in errors:
            print(f'Infographic generation failed for {run}: {error}', file=sys.stderr)
            links.append(f'Infographic generation failed: {error}')
    return links


def run_job(db, state, gpu=None, *, pause_server=False):
    # The lock spans the reservation and report. A crash is retried in a fresh directory.
    target_gpu = _gpu_key(gpu)
    safe_gpu = ''.join(c if c.isalnum() or c in ('-', '_', ',') else '_' for c in target_gpu)
    lock_file = state / ('worker.lock' if target_gpu == 'default' else f'worker-gpu-{safe_gpu}.lock')
    with lock_file.open('a+') as lock:
        try:
            acquire_file_lock(lock, blocking=False)
        except BlockingIOError:
            return
        # Reconcile any stale 'running' jobs for this GPU (holding lock_file proves no worker is active).
        with db:
            for stale_id, stale_payload in db.execute(
                "SELECT id, payload FROM jobs WHERE state = 'running'"
            ).fetchall():
                if _gpu_key(json.loads(stale_payload).get('profile', {}).get('gpu')) == target_gpu:
                    db.execute("UPDATE jobs SET state='failed', updated=? WHERE id=?", (time.time(), stale_id))
        if labflow_recovery_pending(target_gpu):
            # Labflow checks project ownership under its nonblocking GPU lock.
            # A busy GPU, failed recovery or older CLI leaves dispatch deferred.
            try:
                subprocess.run(['labflow', 'recover', '--auto', '--max-attempts', '1',
                                '--gpu', target_gpu, '--project-root', str((state / 'runs').resolve())],
                               check=True, timeout=300)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f'Labflow recovery unavailable: {exc}', file=sys.stderr)
        if labflow_recovery_pending(target_gpu):
            with db:
                for jid, raw_payload in db.execute(
                    "SELECT id, payload FROM jobs WHERE state IN ('queued', 'running')"
                ).fetchall():
                    if _gpu_key(json.loads(raw_payload).get('profile', {}).get('gpu')) == target_gpu:
                        db.execute("UPDATE jobs SET state='deferred' WHERE id=?", (jid,))
            print('Benchmark dispatch deferred while Labflow holds a recovery snapshot')
            return
        row = None
        for candidate_id, candidate_payload in db.execute(
            "SELECT id, payload FROM jobs WHERE state IN ('queued', 'deferred') "
            "ORDER BY updated"
        ).fetchall():
            if _gpu_key(json.loads(candidate_payload).get('profile', {}).get('gpu')) == target_gpu:
                row = (candidate_id, candidate_payload)
                break
        if row is None:
            _notify_unreported_recent(db, state)
            return
        _notify_unreported_recent(db, state)
        job_id, payload = row
        job = json.loads(payload)
        run = state / 'runs' / job_id / str(time.time_ns())
        run.mkdir(parents=True)
        with db:
            db.execute("UPDATE jobs SET state='running', updated=? WHERE id=?", (time.time(), job_id))
        write(run / 'job.json', job)
        summary = {
            'schema_version': SCHEMA_VERSION,
            'job': job,
            'host': platform.uname()._asdict(),
            'environment': _collect_environment(),
            'status': 'failed',
        }
        started = time.monotonic()
        try:
            profile = job['profile']
            if not SHA.fullmatch(profile['baseline']['revision']):
                raise ValueError('Baseline must be pinned to a commit')
            # A pinned repeat uses the baseline artifact verified by the adapter's prepare step.
            release = job['release']
            baseline = profile['baseline']
            pinned_repeat = (
                release['revision'] == baseline['revision'] and 'files' not in release
                and profile.get('prepare') and baseline.get('sha256')
            )
            model_path = None if pinned_repeat else stage_model(state, job)
            if model_path:
                job['model_path'] = model_path
                job['candidate_model_sha256'] = Path(model_path).stem
                write(run / 'job.json', job)
            arguments = [str(run / 'job.json'), str(run)]
            prep_timeout = profile.get('prepare_timeout_seconds', 3600) or None
            run_timeout = profile.get('timeout_seconds', 14400) or None
            use_lf, fallback_reason = _resolve_lease_mode(profile)
            lease_json_path = None
            env = {key: value for key, value in os.environ.items()
                   if key not in {'GH_TOKEN', 'HF_TOKEN', 'GITHUB_TOKEN'}}
            env['AUTOBENCH_RUN_ID'] = f'{job_id[:12]}-{run.name}'
            if use_lf:
                contract_file = _build_freeze_contract(job, run) if profile.get('freeze_attempt') else None
                command, lease_json_path = build_labflow_command(
                    run_dir=run,
                    gpu=target_gpu,
                    adapter_argv=[*profile['command'], *arguments],
                    timeout_s=run_timeout,
                    freeze_contract=contract_file,
                    need_vram_mib=profile.get('need_vram_mib'),
                )
                outer_timeout = None  # Labflow times the child separately from queueing and restore.
                env['AUTOBENCH_LEASE'] = 'labflow'
                summary['lease'] = {'kind': 'labflow'}
            else:
                command = [*profile['command'], *arguments]
                outer_timeout = run_timeout
                env['AUTOBENCH_LEASE'] = 'local'
                summary['lease'] = {'kind': 'local', 'fallback_reason': fallback_reason}
            with (run / 'worker.log').open('w') as log:
                if preparation := profile.get('prepare'):
                    _run_managed([*preparation, *arguments], stdout=log,
                                 stderr=subprocess.STDOUT, env=env,
                                 timeout=prep_timeout)
                if use_lf:
                    _run_managed(command, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, timeout=outer_timeout)
                    if lease_json_path and lease_json_path.is_file():
                        try:
                            summary['lease']['labflow'] = json.loads(lease_json_path.read_text())
                        except (OSError, ValueError):
                            pass
                else:
                    local_lease = _make_local_lease(
                        state,
                        target_gpu,
                        pause_server=bool(pause_server or profile.get('pause_server', False)),
                        router_container=profile.get('router_container'),
                    )
                    with local_lease:
                        summary['lease']['daily_driver'] = local_lease.daily_driver
                        check_capacity(profile.get('need_vram_mib'), target_gpu)
                        _run_managed(command, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, timeout=outer_timeout)
            result = json.loads((run / 'result.json').read_text())
            evaluate_run(state, job, summary['environment'], result)
            write(run / 'result.json', result)
            if result['verdict'] not in ALL_VALID_VERDICTS:
                raise ValueError('Invalid benchmark verdict')
            summary.update(status=result['verdict'], result=result)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, ImportError, RuntimeError) as error:
            summary['error'] = str(error)
            if isinstance(error, subprocess.CalledProcessError) and error.returncode == 75:
                summary.update(status='deferred', error='Deferred by Labflow (exit 75)')
        if summary['status'] == 'failed' and (run / 'performance.json').exists():
            summary['partial_performance'] = json.loads((run / 'performance.json').read_text())
        summary['elapsed_seconds'] = round(time.monotonic() - started, 2)
        write(run / 'summary.json', summary)
        label = job['release']['label']
        lines = [f'# {job["source"]} {label}', '', f'**Verdict** {summary["status"]}', '',
                 f'Candidate commit `{job["release"]["revision"]}`',
                 f'Baseline commit `{job["profile"]["baseline"]["revision"]}`', '',
                 '[Run inputs](job.json) · [Summary and environment](summary.json) · [Worker log](worker.log)']
        if 'error' in summary:
            lines.extend(['', summary['error']])
        if 'partial_performance' in summary:
            lines.extend(['', 'The performance stage completed before a later stage stopped.',
                          '[Recorded performance](performance.json)'])
        if 'result' in summary:
            result = summary['result']
            if reason := result.get('reason'):
                lines.extend(['', reason])
            for attempt in result.get('attempts', []):
                if (run / attempt / 'engine.log').is_file():
                    lines.extend(['', f'[{attempt} engine log]({attempt}/engine.log)'])
            for filename, title in [('probe-checkpoints.json', 'Probe checkpoints'),
                                    ('serving.json', 'Concurrent serving trace'),
                                    ('quality.json', 'Model quality checks'),
                                    ('sweep.json', 'Offload and microbatch sweep')]:
                if (run / filename).is_file():
                    lines.append(f'[{title}]({filename})')
            metrics = result.get('metrics', {})
            if metrics:
                lines.extend(['', '| Metric | Previous | New matched | New tuned |',
                              '| --- | --- | --- | --- |'])
                for metric, values in metrics.items():
                    cells = [str(values.get(column, '—')).replace('|', r'\|')
                             for column in ('baseline', 'matched', 'tuned')]
                    lines.append('| ' + ' | '.join([metric.replace('|', r'\|'), *cells]) + ' |')
        lines.extend(['', *_report_cards(run, summary)])
        try:
            recipe = build_canonical_recipe(job_id, summary, run_dir=run)
            write_verdict_bundle(run, recipe, samples=(summary.get('result') or {}).get('samples'))
            lines.extend(['', '[Release verdict](VERDICT.md) · [Forest plot](verdict.svg) · [HTML report](report.html) · [Recipe](recipe.json)'])
            summary_rows = recipe.get('summary') or []
            if summary_rows and summary['status'] not in ('failed', 'deferred', 'invalid', 'blocked'):
                from harness.screen import comparison_contract_hash
                pid = profile.get('profile_id')
                hist_key = pid or str(job.get('source', 'unknown'))
                safe_key = re.sub(r'[^a-zA-Z0-9._-]+', '_', hist_key)
                contract_hash = (summary.get('result') or {}).get('comparison_contract_hash') or comparison_contract_hash(
                    profile, summary.get('result'), summary.get('environment')
                )
                hist = ProfileHistory(state / 'history' / f'{safe_key}.json')
                ratios = {
                    f"{r['metric']}@{r['length']}" if r.get('length') else r['metric']: r['ratio']
                    for r in summary_rows if isinstance(r.get('ratio'), (int, float))
                }
                cis = {
                    f"{r['metric']}@{r['length']}" if r.get('length') else r['metric']: (r['ci_low'], r['ci_high'])
                    for r in summary_rows
                    if isinstance(r.get('ci_low'), (int, float)) and isinstance(r.get('ci_high'), (int, float))
                }
                if ratios:
                    hist.record_release(
                        revision=job['release']['revision'],
                        label=job['release']['label'],
                        anchor_revision=job['profile']['baseline']['revision'],
                        metrics_ratio_vs_anchor=ratios,
                        metrics_ci_vs_anchor=cis,
                        verdict=summary['status'],
                        profile_id=pid,
                        comparison_contract_hash=contract_hash,
                    )
                    hist.save()
        except (OSError, ValueError, KeyError, TypeError, HonestyViolationError) as error:
            lines.extend(['', f'Verdict bundle skipped: {error}'])
            summary.setdefault('report_errors', []).append(str(error))
            write(run / 'summary.json', summary)
            print(f'Verdict bundle failed for {run}: {error}', file=sys.stderr)
        (run / 'REPORT.md').write_text('\n'.join(lines) + '\n')
        with db:
            db.execute('UPDATE jobs SET state=?, updated=? WHERE id=?',
                       (summary['status'], time.time(), job_id))
        if summary['status'] != 'deferred':
            cleanup_run_scratch(run)
            _cleanup_temp_docker_image(run)
        default_state = Path(__file__).with_name('.autobench').resolve()
        wiki_builder = Path(__file__).with_name('wiki') / 'build.py'
        if state.resolve() == default_state and wiki_builder.is_file():
            try:
                subprocess.run([sys.executable, str(wiki_builder)], check=False, timeout=120)
            except (OSError, subprocess.SubprocessError):
                pass
        if summary['status'] in ('slower', 'regressed') and profile.get('auto_bisect', True):
            try:
                plan_bisect_step(db, job, summary['status'])
            except Exception:
                pass
        _notify_run_complete(state, job_id, job, summary, run)


def _load_notified(state):
    path = state / 'notified-runs.json'
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text())
        return set(data) if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


def _mark_notified(state, marker):
    seen = _load_notified(state)
    seen.add(marker)
    write(state / 'notified-runs.json', sorted(seen))


def _notify_run_complete(state, job_id, job, summary, run):
    """POST a lightweight JSON notification to .autobench/notify-webhook.url if configured."""
    url_file = state / 'notify-webhook.url'
    if not url_file.is_file():
        return False
    url = url_file.read_text().strip()
    if not url.startswith(('https://', 'http://')):
        return False
    marker = f'{job_id}:{Path(run).name}'
    if marker in _load_notified(state):
        return False
    payload = {
        'job_id': job_id,
        'source': job.get('source'),
        'release': job.get('release', {}).get('label'),
        'revision': job.get('release', {}).get('revision'),
        'status': summary.get('status'),
        'elapsed_seconds': summary.get('elapsed_seconds'),
        'run_dir': str(run),
    }
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={'User-Agent': 'autobench/1', 'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=15) as resp:
            resp.read(1024)
        _mark_notified(state, marker)
        return True
    except HTTPError as err:
        # Permanent 4xx client errors (except 408 timeout / 429 rate-limit) must not retry forever.
        if 400 <= int(err.code) < 500 and int(err.code) not in (408, 429):
            _mark_notified(state, marker)
            print(f'Webhook permanently suppressed for {job_id[:8]} (HTTP {err.code}): {err}')
            return False
        print(f'Webhook notification failed for {job_id[:8]} (HTTP {err.code}): {err}')
        return False
    except OSError as err:
        print(f'Webhook notification failed for {job_id[:8]}: {err}')
        return False


def _notify_unreported_recent(db, state):
    """Catch any run finished in the last 2 hours that didn't fire the webhook yet."""
    if not (state / 'notify-webhook.url').is_file():
        return
    cutoff = time.time() - 7200
    for job_id, payload, job_state, updated in db.execute(
        "SELECT id, payload, state, updated FROM jobs "
        "WHERE state NOT IN ('queued', 'running', 'deferred', 'cancelled') AND updated >= ? "
        "ORDER BY updated ASC",
        (cutoff,),
    ).fetchall():
        attempt, summary = latest_run_summary(state, job_id)
        if attempt and summary:
            _notify_run_complete(state, job_id, json.loads(payload), summary, attempt)


def _path_bytes(path):
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink())
    return 0


def cleanup_run_scratch(run_dir, *, dry_run=False):
    """Remove bulky temporary build trees and unpacked runtimes from a finished run."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return 0
    reclaimed = 0
    targets = []
    for name in ('llama-source', 'llama-source-baseline', 'llama-source-candidate',
                 'baseline-runtime', 'candidate-runtime'):
        p = run_dir / name
        if p.exists() or p.is_symlink():
            targets.append(p)
    for tar in run_dir.glob('llama-prism-*.tar.gz'):
        targets.append(tar)
    for child in run_dir.iterdir():
        if SHA.fullmatch(child.name) and child.is_dir() and not child.is_symlink():
            targets.append(child)
    for target in targets:
        try:
            reclaimed += _path_bytes(target)
            if not dry_run:
                if target.is_symlink() or target.is_file():
                    target.unlink(missing_ok=True)
                elif target.is_dir():
                    shutil.rmtree(target)
        except OSError:
            continue
    return reclaimed


def _cleanup_temp_docker_image(run_dir):
    """Remove a freshly built candidate Docker image labeled autobench.temporary=true."""
    iid_file = Path(run_dir) / 'candidate-image.txt'
    if not iid_file.is_file():
        return
    try:
        image_id = iid_file.read_text().strip()
        if not re.fullmatch(r'sha256:[a-f0-9]{64}', image_id):
            return
        label = subprocess.check_output(
            ['docker', 'image', 'inspect', '--format', '{{index .Config.Labels "autobench.temporary"}}', image_id],
            text=True, stderr=subprocess.DEVNULL, timeout=15,
        ).strip()
        if label == 'true':
            subprocess.run(['docker', 'image', 'rm', image_id],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def cmd_gc(db, state, config, args):
    reclaimed_runs = 0
    pruned_run_count = 0
    if args.prune_runs:
        runs_root = state / 'runs'
        if runs_root.is_dir():
            for attempt in sorted(runs_root.glob('*/*')):
                if not attempt.is_dir() or not (attempt / 'summary.json').is_file():
                    continue
                freed = cleanup_run_scratch(attempt, dry_run=args.dry_run)
                if freed:
                    reclaimed_runs += freed
                    pruned_run_count += 1
        prefix = '[dry-run] Would reclaim' if args.dry_run else 'Reclaimed'
        print(f'{prefix} {reclaimed_runs / 1e9:.2f} GB from {pruned_run_count} finished run(s).')

    if args.max_artifact_gb is not None:
        cache = state / 'artifacts'
        if not cache.is_dir():
            print('No artifacts cache directory.')
            return
        pinned_hashes = set()
        for profile in config.get('profiles', []):
            sha = (profile.get('baseline') or {}).get('sha256')
            if sha:
                pinned_hashes.add(sha)
        for (payload,) in db.execute(
            "SELECT payload FROM jobs WHERE state IN ('queued', 'running', 'deferred')"
        ).fetchall():
            job = json.loads(payload)
            for item in job.get('release', {}).get('files', []):
                if item.get('hash'):
                    pinned_hashes.add(item['hash'])
            sha = (job.get('profile', {}).get('baseline') or {}).get('sha256')
            if sha:
                pinned_hashes.add(sha)
        files = []
        total_bytes = 0
        for path in cache.glob('*.gguf'):
            if path.is_symlink():
                continue
            stat = path.stat()
            total_bytes += stat.st_size
            files.append((stat.st_mtime, stat.st_size, path))
        budget = int(args.max_artifact_gb * 1e9)
        reclaimed_artifacts = 0
        evicted = 0
        for _, size, path in sorted(files):
            if total_bytes - reclaimed_artifacts <= budget:
                break
            if path.stem in pinned_hashes and not args.include_pinned:
                continue
            reclaimed_artifacts += size
            evicted += 1
            if not args.dry_run:
                path.unlink(missing_ok=True)
            else:
                print(f'  [dry-run] evict {path.name} ({size / 1e9:.2f} GB)')
        prefix = '[dry-run] Would evict' if args.dry_run else 'Evicted'
        print(f'{prefix} {evicted} artifact(s) ({reclaimed_artifacts / 1e9:.2f} GB); '
              f'remaining cache ~{(total_bytes - reclaimed_artifacts) / 1e9:.2f} GB '
              f'(budget {args.max_artifact_gb:g} GB).')


def format_age(timestamp, now=None):
    if not timestamp:
        return '-'
    delta = max(0, int((now or time.time()) - timestamp))
    if delta < 60:
        return f'{delta}s'
    if delta < 3600:
        return f'{delta // 60}m'
    if delta < 86400:
        return f'{delta // 3600}h'
    return f'{delta // 86400}d'


def latest_run_dir(state, job_id):
    runs_dir = state / 'runs' / job_id
    if not runs_dir.is_dir():
        return None
    attempts = sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    return attempts[-1] if attempts else None


def latest_run_summary(state, job_id):
    attempt = latest_run_dir(state, job_id)
    if not attempt:
        return None, None
    summary_path = attempt / 'summary.json'
    if not summary_path.is_file():
        return attempt, None
    try:
        return attempt, json.loads(summary_path.read_text())
    except (OSError, ValueError):
        return attempt, None


def resolve_job_ids(db, prefixes):
    all_ids = [row[0] for row in db.execute('SELECT id FROM jobs')]
    resolved = []
    for prefix in prefixes:
        matches = [job_id for job_id in all_ids if job_id.startswith(prefix)]
        if not matches:
            raise ValueError(f'No job matches prefix {prefix!r}')
        if len(matches) > 1:
            raise ValueError(f'Ambiguous job prefix {prefix!r} ({len(matches)} matches)')
        resolved.append(matches[0])
    return resolved


def cmd_status(db, state, args):
    counts = {table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
              for table in ('releases', 'publishers', 'jobs')}
    state_counts = Counter(row[0] for row in db.execute('SELECT state FROM jobs'))
    breakdown = ', '.join(f'{n} {st}' for st, n in state_counts.most_common())
    print(f"releases: {counts['releases']}  |  publishers: {counts['publishers']}  |  "
          f"jobs: {counts['jobs']}" + (f' ({breakdown})' if breakdown else ''))
    rows = db.execute('SELECT id, payload, state, updated FROM jobs ORDER BY updated DESC').fetchall()
    filtered = []
    for job_id, payload, job_state, updated in rows:
        if args.state and job_state != args.state:
            continue
        job = json.loads(payload)
        source = job.get('source', '?')
        if args.source and args.source.casefold() not in source.casefold():
            continue
        filtered.append((job_id, job, job_state, updated))
    if not filtered:
        print('No matching jobs.')
        return
    shown = filtered if args.all or args.limit == 0 else filtered[:args.limit]
    now = time.time()
    print(f"\n{'ID':8s}  {'STATE':12s}  {'AGE':>4s}  {'SOURCE':42s}  {'RELEASE':14s}  DETAIL")
    print('-' * 110)
    for job_id, job, job_state, updated in shown:
        source = job.get('source', '?')
        short_source = source.removeprefix('huggingface.co/').removeprefix('github.com/')
        if len(short_source) > 42:
            short_source = short_source[:39] + '...'
        label = str(job.get('release', {}).get('label', '?'))[:14]
        _, summary = latest_run_summary(state, job_id)
        detail = ''
        if summary:
            detail = (summary.get('result') or {}).get('reason') or summary.get('error') or ''
            detail = ' '.join(detail.split())
            if len(detail) > 64:
                detail = detail[:61] + '...'
        print(f'{job_id[:8]:8s}  {job_state:12s}  {format_age(updated, now):>4s}  '
              f'{short_source:42s}  {label:14s}  {detail}')
    if len(filtered) > len(shown):
        print(f'\nShowing {len(shown)} of {len(filtered)} jobs (use --all or --limit 0 to see all).')


def cmd_show(db, state, args):
    job_id, = resolve_job_ids(db, [args.job])
    payload, job_state, updated = db.execute(
        'SELECT payload, state, updated FROM jobs WHERE id = ?', (job_id,)
    ).fetchone()
    job = json.loads(payload)
    when = datetime.fromtimestamp(updated, timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC') if updated else '-'
    print(f'Job:       {job_id}')
    print(f'State:     {job_state} (updated {when})')
    print(f'Source:    {job.get("source")}')
    release = job.get('release', {})
    print(f'Release:   {release.get("label")} ({release.get("revision")})')
    profile = job.get('profile', {})
    print(f'Baseline:  {profile.get("baseline", {}).get("revision")}')
    if workload := profile.get('workload'):
        print(f'Workload:  {workload}')
    runs_dir = state / 'runs' / job_id
    attempts = sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.name) if runs_dir.is_dir() else []
    print(f'Attempts:  {len(attempts)}')
    if attempts:
        latest = attempts[-1]
        print(f'Latest:    {latest}')
        for name in ('REPORT.md', 'benchmark.png', 'worker.log'):
            if (latest / name).is_file():
                print(f'  {name:14s} {latest / name}')
        _, summary = latest_run_summary(state, job_id)
        if summary:
            if elapsed := summary.get('elapsed_seconds'):
                print(f'Elapsed:   {elapsed}s')
            if error := summary.get('error'):
                print(f'Error:     {error}')
            result = summary.get('result') or {}
            if reason := result.get('reason'):
                print(f'Reason:    {reason}')
            if metrics := result.get('metrics'):
                print('Metrics:')
                for metric, values in metrics.items():
                    base = values.get('baseline', '—')
                    matched = values.get('matched', values.get('tuned', '—'))
                    print(f'  {metric:28s} baseline={base}  candidate={matched}')


def _metric_number(value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = re.search(r'-?\d+(?:\.\d+)?', value)
        if m:
            return float(m.group(0))
    return None


def build_canonical_recipe(job_id, summary, run_dir=None):
    """Build a Part-5 canonical result/recipe dict (additive over v1 keys)."""
    job = summary.get('job', {})
    profile = job.get('profile', {})
    release = job.get('release', {})
    baseline = profile.get('baseline') or {}
    result = summary.get('result') or {}
    run_path = Path(run_dir) if run_dir else None

    build_prov = {}
    env_file_data = {}
    if run_path:
        bp = run_path / 'build-provenance.json'
        if bp.is_file():
            try:
                build_prov = json.loads(bp.read_text())
            except (OSError, ValueError):
                build_prov = {}
        ef = run_path / 'environment.json'
        if ef.is_file():
            try:
                env_file_data = json.loads(ef.read_text())
            except (OSError, ValueError):
                env_file_data = {}

    arms_prov = build_prov.get('arms') or {}
    b_arm = arms_prov.get('baseline') or {}
    c_arm = arms_prov.get('candidate') or {}
    model_sha = baseline.get('model_sha256') or baseline.get('sha256')
    model_file = profile.get('fixture') or profile.get('model_file')
    candidate_sha = job.get('candidate_model_sha256') or model_sha

    model_release = str(job.get('source', '')).startswith('huggingface.co/')
    subject = {
        'baseline': {
            'engine': {
                'name': (job.get('source') or '').split('/')[-1],
                'repo': job.get('source'),
                'commit_sha': baseline.get('revision'),
                'tag': baseline.get('label'),
                'binary_sha256': b_arm.get('binary_sha256') or baseline.get('server_sha256'),
                'image_digest': b_arm.get('image_digest'),
                'image_id': b_arm.get('image_id') or baseline.get('image'),
                'build': {
                    'recipe_sha256': b_arm.get('recipe_sha256'),
                    'cmake_cache_sha256': b_arm.get('cmake_cache_sha256'),
                    'toolchain_digest': b_arm.get('toolchain_digest') or profile.get('builder_image'),
                    'cmake_flags': b_arm.get('cmake_flags') or [],
                    'gpu_targets': b_arm.get('gpu_targets') or profile.get('gpu_targets'),
                    'runtime_version': b_arm.get('runtime_version'),
                },
            },
            'model': {
                'repo': job.get('source') if str(job.get('source', '')).startswith('huggingface.co/') else None,
                'revision': baseline.get('model_revision') or (baseline.get('revision') if model_release else None),
                'file': model_file,
                'sha256': model_sha,
            },
        },
        'candidate': {
            'engine': {
                'name': (job.get('source') or '').split('/')[-1],
                'repo': job.get('source'),
                'commit_sha': release.get('revision'),
                'tag': release.get('label'),
                'binary_sha256': c_arm.get('binary_sha256'),
                'image_digest': c_arm.get('image_digest'),
                'image_id': c_arm.get('image_id'),
                'build': {
                    'recipe_sha256': c_arm.get('recipe_sha256'),
                    'cmake_cache_sha256': c_arm.get('cmake_cache_sha256'),
                    'toolchain_digest': c_arm.get('toolchain_digest') or profile.get('builder_image'),
                    'cmake_flags': c_arm.get('cmake_flags') or [],
                    'gpu_targets': c_arm.get('gpu_targets') or profile.get('gpu_targets'),
                    'runtime_version': c_arm.get('runtime_version'),
                },
            },
            'model': {
                'repo': job.get('source') if str(job.get('source', '')).startswith('huggingface.co/') else None,
                'revision': release.get('revision') if model_release else baseline.get('model_revision'),
                'file': job.get('model_path') or model_file,
                'sha256': candidate_sha,
            },
        },
        'recipe_matched': build_prov.get('recipe_matched'),
    }

    if model_release:
        for arm in ('baseline', 'candidate'):
            engine = subject[arm]['engine']
            engine.update(name=profile.get('engine_name'), repo=profile.get('engine_repo'),
                          commit_sha=profile.get('engine_revision'), tag=None)
    res_cfg = result.get('config') or {}
    config_block = {
        'requested_args': res_cfg.get('requested_args') or profile.get('engine_flags') or profile.get('default_engine_flags') or [],
        'effective': res_cfg.get('effective') or {},
        'baseline_effective': res_cfg.get('baseline_effective') or {},
        'effective_match': res_cfg.get('effective_match'),
        'diffs': res_cfg.get('diffs') or [],
        'sampling': res_cfg.get('sampling') or {
            'temperature': 0,
            'seed': 42,
            'ignore_eos': True,
            'n_predict': env_file_data.get('decode_tokens') or profile.get('decode_tokens', 192),
        },
    }

    workload_block = {
        'prompt_sha256': result.get('prompt_sha256'),
        'suite': (profile.get('suites') or [None])[0],
        'suites': profile.get('suites') or [],
        'lengths': list(env_file_data.get('prefill_lengths') or profile.get('prefill_lengths') or []),
        'context_size': profile.get('context_size'),
        'decode_tokens': env_file_data.get('decode_tokens') or profile.get('decode_tokens', 192),
        'context_decode_tokens': profile.get('context_decode_tokens', 128),
        'cache_prompt': False,
    }

    design_block = result.get('design') or {
        'blocks': profile.get('blocks', 2),
        'order': result.get('order') or ['baseline', 'candidate', 'baseline'],
        'randomization_seed': profile.get('randomization_seed'),
        'soak_s': profile.get('soak_s', 0),
        'escalated': bool(result.get('escalated', False)),
    }

    env_block = summary.get('environment') or {
        'platform_kind': 'unavailable: legacy run',
        'os': (summary.get('host') or {}).get('system'),
        'kernel': (summary.get('host') or {}).get('release'),
    }

    return {
        # Legacy v1 keys (preserved for backwards compatibility)
        'schema': 'autobench.recipe.v2',
        'schema_version': SCHEMA_VERSION,
        'job_id': job_id,
        'source': job.get('source'),
        'release': release.get('label'),
        'revision': release.get('revision'),
        'baseline_revision': baseline.get('revision'),
        'backend': profile.get('backend', 'rocm'),
        'context_size': profile.get('context_size'),
        'gpu_layers': profile.get('gpu_layers'),
        'engine_flags': profile.get('engine_flags') or profile.get('default_engine_flags') or [],
        'host': {k: (summary.get('host') or {}).get(k) for k in ('system', 'release', 'machine')},
        'verdict': result.get('verdict_block') or summary.get('status'),
        'metrics': result.get('metrics', {}),
        # Canonical Part 5 blocks
        'run': {
            'id': job_id,
            'created_at': summary.get('created_at'),
            'autobench_version': AUTOBENCH_VERSION,
            'adapter': (profile.get('command') or [None])[-1],
            'harness_sha256': env_file_data.get('harness_sha256'),
            'elapsed_seconds': summary.get('elapsed_seconds'),
        },
        'subject': subject,
        'config': config_block,
        'workload': workload_block,
        'design': design_block,
        'environment': env_block,
        'preflight': summary.get('preflight') or result.get('preflight'),
        'contention': result.get('contention'),
        'summary': result.get('summary') or [],
        'quality': result.get('quality'),
        'report_errors': summary.get('report_errors', []),
        'lease': summary.get('lease') or {'kind': 'labflow' if _should_use_labflow(profile) else 'local'},
    }


def cmd_export_recipe(db, state, args):
    job_id, = resolve_job_ids(db, [args.job])
    attempt, summary = latest_run_summary(state, job_id)
    if not summary:
        raise SystemExit(f'No completed summary.json found for {job_id[:8]}')
    recipe = build_canonical_recipe(job_id, summary, run_dir=attempt)
    print(json.dumps(recipe, indent=2))


def _extract_numeric_metrics(summary):
    """Read numeric metric values directly from canonical summary[] first, falling back to legacy metrics."""
    out = {}
    res = summary.get('result') or {}
    for row in res.get('summary') or []:
        key = f"{row['metric']}@{row['length']}" if row.get('length') else str(row.get('metric', ''))
        cand = (row.get('candidate') or {}).get('median')
        if isinstance(cand, (int, float)):
            out[key] = float(cand)
    for key, vals in (res.get('metrics') or {}).items():
        if key in out or not isinstance(vals, dict):
            continue
        raw = vals.get('matched', vals.get('tuned'))
        if isinstance(raw, (int, float)):
            out[key] = float(raw)
        else:
            num = _metric_number(raw)
            if num is not None:
                out[key] = num
    return out


def cmd_compare(db, state, args):
    id_a, id_b = resolve_job_ids(db, [args.job_a, args.job_b])
    _, sum_a = latest_run_summary(state, id_a)
    _, sum_b = latest_run_summary(state, id_b)
    if not sum_a or not sum_b:
        raise SystemExit('Both jobs must have a completed summary.json to compare.')
    nums_a = _extract_numeric_metrics(sum_a)
    nums_b = _extract_numeric_metrics(sum_b)
    keys = sorted(set(nums_a) | set(nums_b))
    print(f'A: {id_a[:8]} ({sum_a.get("status")})  vs  B: {id_b[:8]} ({sum_b.get("status")})')
    if not keys:
        print('No comparable metrics recorded.')
        return
    print(f"\n{'METRIC':32s}  {'JOB A':>14s}  {'JOB B':>14s}  {'DELTA':>10s}")
    print('-' * 76)
    for key in keys:
        na, nb = nums_a.get(key), nums_b.get(key)
        va = f'{na:.3f}' if na is not None else '—'
        vb = f'{nb:.3f}' if nb is not None else '—'
        delta = f'{((nb - na) / na) * 100:+.1f}%' if (na and nb is not None) else '—'
        print(f'{key[:32]:32s}  {va:>14s}  {vb:>14s}  {delta:>10s}')


def cmd_logs(db, state, args):
    job_id, = resolve_job_ids(db, [args.job])
    attempt = latest_run_dir(state, job_id)
    if not attempt or not (attempt / 'worker.log').is_file():
        raise SystemExit(f'No worker.log found for job {job_id[:8]}')
    log_path = attempt / 'worker.log'
    lines = log_path.read_text(errors='replace').splitlines()
    for line in (lines[-args.tail:] if args.tail > 0 else lines):
        print(line)
    if not args.follow:
        return
    try:
        with log_path.open('r', errors='replace') as fh:
            fh.seek(0, os.SEEK_END)
            while True:
                chunk = fh.read()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                else:
                    time.sleep(0.5)
    except KeyboardInterrupt:
        pass


def cmd_install_systemd(args):
    if sys.platform != 'linux' and args.dir == '~/.config/systemd/user':
        print(
            f'systemd user units are Linux-only (detected {sys.platform}). '
            'On macOS use launchd (~Library/LaunchAgents); on Windows use Task Scheduler, '
            'or pass --dir explicitly to export unit files anyway.'
        )
        return
    repo_dir = Path(__file__).resolve().parent
    target_dir = Path(args.dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    units = {
        'autobench-watch.service': f'[Unit]\nDescription=Autobench upstream release poll\n\n[Service]\nType=oneshot\nWorkingDirectory={repo_dir}\nExecStart={py} {repo_dir / "autobench.py"} poll\n',
        'autobench-watch.timer': '[Unit]\nDescription=Poll upstreams every 30 minutes\n\n[Timer]\nOnBootSec=5min\nOnUnitActiveSec=30min\nPersistent=true\n\n[Install]\nWantedBy=timers.target\n',
        'autobench-worker.service': f'[Unit]\nDescription=Autobench queued benchmark worker\n\n[Service]\nType=oneshot\nWorkingDirectory={repo_dir}\nExecStart={py} {repo_dir / "autobench.py"} work\n',
        'autobench-worker.timer': '[Unit]\nDescription=Dispatch queued benchmarks every 5 minutes\n\n[Timer]\nOnBootSec=2min\nOnUnitActiveSec=5min\n\n[Install]\nWantedBy=timers.target\n',
        'autobench-wiki.service': f'[Unit]\nDescription=Autobench local wiki builder\n\n[Service]\nType=oneshot\nWorkingDirectory={repo_dir}\nExecStart={py} {repo_dir / "wiki/build.py"}\n',
        'autobench-wiki.timer': '[Unit]\nDescription=Rebuild local wiki every 15 minutes\n\n[Timer]\nOnBootSec=3min\nOnUnitActiveSec=15min\n\n[Install]\nWantedBy=timers.target\n',
    }
    for name, content in units.items():
        (target_dir / name).write_text(content)
    print(f'Wrote {len(units)} systemd user units to {target_dir}')
    print('Run: systemctl --user daemon-reload && systemctl --user enable --now autobench-watch.timer autobench-worker.timer autobench-wiki.timer')


def cmd_cancel(db, args):
    if args.jobs:
        targets = resolve_job_ids(db, args.jobs)
        eligible = {'queued', 'deferred'}
        changed = 0
        with db:
            for job_id in targets:
                row = db.execute('SELECT state FROM jobs WHERE id = ?', (job_id,)).fetchone()
                if row and row[0] in eligible:
                    db.execute("UPDATE jobs SET state='cancelled', updated=? WHERE id=?",
                               (time.time(), job_id))
                    changed += 1
                    print(f'cancelled {job_id[:8]} (was {row[0]})')
                elif row:
                    print(f'skipped   {job_id[:8]} (state is {row[0]})')
        print(f'Cancelled {changed} job(s).')
        return
    if not args.source:
        raise SystemExit('Specify job ID prefixes or --source to cancel.')
    target_state = args.state or 'queued'
    changed = 0
    with db:
        for job_id, payload, job_state in db.execute(
            'SELECT id, payload, state FROM jobs WHERE state = ?', (target_state,)
        ).fetchall():
            source = json.loads(payload).get('source', '')
            if args.source.casefold() in source.casefold():
                db.execute("UPDATE jobs SET state='cancelled', updated=? WHERE id=?",
                           (time.time(), job_id))
                changed += 1
                print(f'cancelled {job_id[:8]}  {source}')
    print(f'Cancelled {changed} job(s).')


def cmd_retry(db, args):
    retryable = {'failed', 'cancelled', 'deferred', 'skipped'}
    targets = []
    if args.jobs:
        for job_id in resolve_job_ids(db, args.jobs):
            row = db.execute('SELECT state FROM jobs WHERE id = ?', (job_id,)).fetchone()
            if row and row[0] in retryable:
                targets.append((job_id, row[0]))
            elif row:
                print(f'skipped {job_id[:8]} (state is {row[0]})')
    elif args.failed or args.source:
        for job_id, payload, job_state in db.execute('SELECT id, payload, state FROM jobs').fetchall():
            if job_state not in retryable:
                continue
            if args.failed and job_state != 'failed':
                continue
            source = json.loads(payload).get('source', '')
            if args.source and args.source.casefold() not in source.casefold():
                continue
            targets.append((job_id, job_state))
    else:
        raise SystemExit('Specify job ID prefixes, --failed, or --source to retry.')
    with db:
        for job_id, prev in targets:
            db.execute("UPDATE jobs SET state='queued', updated=? WHERE id=?", (time.time(), job_id))
            print(f'queued {job_id[:8]} (was {prev})')
    print(f'Re-queued {len(targets)} job(s).')


def cmd_enqueue(db, config, args):
    profile = dict(_select_runnable_profile(config, args.profile))
    tier = getattr(args, 'tier', None)
    if tier:
        profile['screening_tier'] = tier
    source_key = profile.get('watch')
    rows = db.execute('SELECT source, identity, payload FROM releases').fetchall()
    matching_releases = [
        (src, ident, json.loads(payload)) for src, ident, payload in rows
        if re.fullmatch(profile['source'], src)
    ]
    if getattr(args, 'baseline', False):
        if not source_key:
            raise SystemExit('Profile lacks a concrete watch key for baseline repeats')
        key = source_key
        rev = profile['baseline']['revision']
        release = {'revision': rev, 'label': args.label or f'baseline-{rev[:8]}'}
        identity = digest([release['revision'], release['label']])
    elif args.revision:
        if not SHA.fullmatch(args.revision):
            raise SystemExit('Revision must be a full 40-character SHA')
        chosen = next((r for r in matching_releases if r[2].get('revision') == args.revision), None)
        if chosen:
            key, identity, release = chosen
        else:
            if not source_key:
                raise SystemExit('Profile lacks a concrete watch key for synthetic revisions')
            key = source_key
            release = {'revision': args.revision, 'label': args.label or args.revision[:12]}
            identity = digest([release['revision'], release['label']])
    else:
        if not matching_releases:
            raise SystemExit(f'No observed releases in DB for {profile.get("watch") or profile["source"]}')
        key, identity, release = matching_releases[-1]
    job = {'source': key, 'release': release, 'profile': profile}
    job_id = digest([key, identity, profile])
    with db:
        db.execute('INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?)',
                   (job_id, json.dumps(job), 'queued', time.time()))
    tier_note = f' [tier={tier}]' if tier else ''
    print(f'queued {job_id[:8]}  {key}  {release.get("label")} ({release.get("revision")[:12]}){tier_note}')


def plan_bisect_step(db, job, status, *, max_steps=None, commit_lister=None):
    """Queue midpoint bisect candidate between last-good and first-bad (skipped releases first, then commits)."""
    profile = job.get('profile') or {}
    source = job.get('source')
    command = profile.get('command')
    bisect_meta = profile.get('bisect') or {}
    step = int(bisect_meta.get('step', 0))
    cap = int(max_steps if max_steps is not None else profile.get('bisect_max_steps', 8))
    if step >= cap:
        return None

    bad_rev = (job.get('release') or {}).get('revision')
    good_rev = bisect_meta.get('good') or (profile.get('baseline') or {}).get('revision')

    # Gather skipped releases for this source/profile in chronological order
    target_key = _profile_supersession_key(source, profile)
    skipped = []
    for jid, payload, jstate, updated in db.execute(
        "SELECT id, payload, state, updated FROM jobs WHERE state = 'skipped' ORDER BY updated ASC"
    ).fetchall():
        row_job = json.loads(payload)
        if _profile_supersession_key(row_job.get('source'), row_job.get('profile')) == target_key:
            rev = (row_job.get('release') or {}).get('revision')
            if rev and rev not in (good_rev, bad_rev):
                skipped.append((jid, row_job))

    if skipped:
        mid_id, mid_job = skipped[len(skipped) // 2]
        mid_profile = dict(mid_job['profile'])
        mid_profile['bisect'] = {'good': good_rev, 'bad': bad_rev, 'step': step + 1, 'max_steps': cap, 'via': 'skipped_release'}
        mid_job['profile'] = mid_profile
        with db:
            db.execute("UPDATE jobs SET payload=?, state='queued', updated=? WHERE id=?",
                       (json.dumps(mid_job), time.time(), mid_id))
        return mid_id

    # Fallback: bisect commits between good_rev and bad_rev when commit_lister is provided
    if commit_lister and good_rev and bad_rev:
        commits = [c for c in commit_lister(source, good_rev, bad_rev) if SHA.fullmatch(c) and c not in (good_rev, bad_rev)]
        if commits:
            mid_rev = commits[len(commits) // 2]
            rel = {'revision': mid_rev, 'label': f'bisect-{mid_rev[:10]}'}
            new_profile = dict(profile)
            new_profile['bisect'] = {'good': good_rev, 'bad': bad_rev, 'step': step + 1, 'max_steps': cap, 'via': 'commit'}
            new_job = {'source': source, 'release': rel, 'profile': new_profile}
            ident = digest([mid_rev, rel['label']])
            new_id = digest([source, ident, new_profile])
            with db:
                db.execute('INSERT OR IGNORE INTO jobs VALUES (?, ?, ?, ?)',
                           (new_id, json.dumps(new_job), 'queued', time.time()))
            return new_id
    return None


def cmd_ab(args, *, state=None, runner=None, lease_factory=None):
    """Standalone A/B comparison: `autobench ab <old-ref> <new-ref> --model PATH.gguf`."""
    model_path = Path(args.model).expanduser().resolve(strict=True)
    if not model_path.is_file():
        raise SystemExit(f'Model file not found: {model_path}')

    out_dir = Path(args.output).expanduser().resolve() if args.output else (
        (Path(state) if state else _default_paths()[1]) / 'ab' / f'{digest([args.old_ref, args.new_ref])[:12]}-{time.time_ns()}'
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise ValueError('Choose an empty output directory for each comparison')
    state_dir = Path(state) if state else out_dir.parent
    state_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _execute_ab(args, state_dir, model_path, out_dir, runner, lease_factory)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        if not (out_dir / 'summary.json').exists():
            job = {'source': args.repo, 'release': {'label': args.new_ref, 'revision': args.new_ref},
                   'profile': {'baseline': {'revision': args.old_ref}}}
            if (out_dir / 'job.json').exists():
                job = json.loads((out_dir / 'job.json').read_text())
            failure = dict(job=job, status='failed', error=str(exc) or type(exc).__name__)
            for path, field in [('preflight.json', 'preflight'), ('lease.json', 'lease'),
                                ('result.json', 'partial_performance')]:
                if (out_dir / path).exists():
                    try:
                        failure[field] = json.loads((out_dir / path).read_text())
                    except ValueError:
                        pass
            write(out_dir / 'summary.json', failure)
            links = _report_cards(out_dir, failure)
            links += [f'[{p.name}]({p.name})' for p in out_dir.glob('*.log')]
            (out_dir / 'REPORT.md').write_text('\n\n'.join(['# Comparison failed', failure['error'],
                '[Summary](summary.json)', *links]) + '\n')
        print(f'Comparison error. Evidence in {out_dir}', file=sys.stderr)
        raise


def _execute_ab(args, state_dir, model_path, out_dir, runner, lease_factory):
    model_sha = _cached_file_sha256(state_dir, model_path)

    platform_kind = detect_platform()
    if args.backend == 'auto':
        backend = {
            'darwin': 'metal',
            'linux-nvidia': 'cuda',
            'wsl': 'rocm',
            'linux-amd': 'rocm',
            'windows': 'cuda' if shutil.which('nvidia-smi') else 'vulkan',
        }.get(platform_kind, 'vulkan')
    else:
        backend = args.backend

    suite_def = load_suite(args.suite)
    pkg_dir = Path(__file__).resolve().parent
    baseline_bin = getattr(args, 'baseline_bin', None)
    candidate_bin = getattr(args, 'candidate_bin', None)
    if args.adapter:
        adapter_cmd = list(args.adapter)
    else:
        a, b = prepare_native(out_dir, args.repo, (args.old_ref, args.new_ref),
                              (baseline_bin, candidate_bin), backend)
        baseline_bin, candidate_bin = a['path'], b['path']
        adapter_cmd = [sys.executable, str(pkg_dir / 'adapters' / 'native-llama.py')]

    profile = {
        'source': args.repo,
        'watch': args.repo,
        'backend': backend,
        'use_labflow': bool(args.use_labflow),
        'pause_server': bool(args.pause_server),
        'fixture': str(model_path),
        'baseline_bin': str(Path(baseline_bin).expanduser().resolve()) if baseline_bin else None,
        'candidate_bin': str(Path(candidate_bin).expanduser().resolve()) if candidate_bin else None,
        'context_size': int(args.context_size or suite_def.get('context_size', 131072)),
        'prefill_lengths': suite_def.get('prefill_lengths', [4096, 32768]),
        'context_decode_tokens': int(suite_def.get('context_decode_tokens', 128)),
        'decode_tokens': int(suite_def.get('context_decode_tokens', 128)),
        'prefill_repeats': suite_def.get('repeats'),
        'blocks': getattr(args, 'blocks', 2),
        'check_output': getattr(args, 'check_output', False),
        'gpu': args.gpu,
        'suites': [args.suite],
        'command': adapter_cmd,
        'baseline': {'revision': args.old_ref if args.adapter else a['commit_sha'], 'model_sha256': model_sha},
        'workload': f'Standalone A/B ({args.suite})',
    }
    job = {
        'source': args.repo,
        'release': {'label': args.new_ref[:12], 'revision': args.new_ref if args.adapter else b['commit_sha']},
        'profile': profile,
        'model_path': str(model_path),
    }
    write(out_dir / 'job.json', job)
    summary = {
        'schema_version': SCHEMA_VERSION,
        'job': job,
        'host': platform.uname()._asdict(),
        'environment': _collect_environment(),
        'status': 'failed',
        'lease': {'kind': 'labflow' if args.use_labflow else 'local'},
    }
    started = time.monotonic()
    env = {k: v for k, v in os.environ.items() if k not in {'GH_TOKEN', 'HF_TOKEN', 'GITHUB_TOKEN'}}
    env['AUTOBENCH_LEASE'] = 'labflow' if args.use_labflow else 'local'
    env['AUTOBENCH_RUN_ID'] = f'ab-{out_dir.name}'
    if args.gpu is not None and str(args.gpu).isdigit():
        env.update(ROCR_VISIBLE_DEVICES=str(args.gpu), HIP_VISIBLE_DEVICES=str(args.gpu),
                   CUDA_VISIBLE_DEVICES=str(args.gpu))

    run_fn = runner or _run_managed
    make_lease = lease_factory or _make_local_lease
    argv = [*adapter_cmd, str(out_dir / 'job.json'), str(out_dir)]

    with (out_dir / 'worker.log').open('w') as log:
        if args.use_labflow:
            cmd, lease_json = build_labflow_command(
                run_dir=out_dir, gpu=_gpu_key(args.gpu), adapter_argv=argv, timeout_s=args.timeout,
                need_vram_mib=getattr(args, 'need_vram_mib', None)
            )
            run_fn(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=None)
            if lease_json.is_file():
                summary['lease']['labflow'] = json.loads(lease_json.read_text())
        else:
            with make_lease(state_dir, _gpu_key(args.gpu), pause_server=bool(args.pause_server)) as lease:
                summary['lease']['daily_driver'] = lease.daily_driver
                check_capacity(getattr(args, 'need_vram_mib', None), _gpu_key(args.gpu))
                run_fn(argv, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=args.timeout)

    result = json.loads((out_dir / 'result.json').read_text())
    evaluate_run(state_dir, job, summary['environment'], result)
    write(out_dir / 'result.json', result)
    if result.get('verdict') not in ALL_VALID_VERDICTS:
        raise ValueError('Invalid benchmark verdict')
    summary.update(status=result['verdict'], result=result, elapsed_seconds=round(time.monotonic() - started, 2))
    write(out_dir / 'summary.json', summary)

    job_id = digest([args.repo, profile['baseline']['revision'], job['release']['revision'], model_sha, args.suite, backend])
    recipe = build_canonical_recipe(job_id, summary, run_dir=out_dir)
    links = _report_cards(out_dir, summary)
    recipe['report_errors'] = summary.get('report_errors', [])
    bundle = write_verdict_bundle(out_dir, recipe, samples=result.get('samples'))
    md_text = bundle['markdown'].read_text() + '\n' + '\n\n'.join(links) + '\n'
    bundle['markdown'].write_text(md_text)
    (out_dir / 'REPORT.md').write_text(md_text + '\n[Recipe](recipe.json) · [Offline report](report.html)\n')
    print(md_text)
    print(f'Report saved to {out_dir / "REPORT.md"}')
    return out_dir, recipe


def cmd_arena(config, state, args):
    """Run a counterbalanced cross-engine arena for a track and publish cards + leaderboard."""
    from harness.arena import run_arena
    out_dir = Path(args.output).expanduser().resolve() if args.output else None
    payload = run_arena(
        config,
        state,
        args.track,
        profile_ids=args.profiles or None,
        blocks=args.blocks,
        tier=args.tier,
        decode_tokens=args.decode_tokens,
        dry_run=bool(args.dry_run),
        skip_preflight=bool(args.skip_preflight),
        out_dir=out_dir,
        update_leaderboard=not bool(args.no_leaderboard),
    )
    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return payload
    exp_dir = out_dir or (state / 'arenas' / payload['ranked_experiment_id'])
    print(f"Arena {payload['ranked_experiment_id']} complete ({payload['track_id']}, tier={payload['tier']}, blocks={payload['blocks']})")
    for arm in payload['arms']:
        print(
            f"  {arm['profile_id']:<34}  status={arm['status']:<16}  "
            f"res={arm['residency_class']:<27}  peak={arm.get('gpu_peak_mib')} MiB  "
            f"pp32k={arm.get('prefill_32k')}  tg32k={arm.get('decode_32k')}"
        )
    print(f"Report:  {exp_dir / 'REPORT.md'}")
    print(f"Receipt: {exp_dir / 'arena-result.json'}")
    return payload


def _build_perplexity_argv(runtime_path, model_path, work_dir, corpus_path, *, image=None, gpu_layers=99, extra_flags=None):
    """Build native or ROCm-Docker argv invoking llama-perplexity with matching host/container paths."""
    rt = Path(runtime_path).expanduser().resolve()
    bin_path = rt if rt.is_file() else (rt / 'llama-perplexity')
    rt_dir = bin_path.parent
    model = Path(model_path).expanduser().resolve()
    wd = Path(work_dir).expanduser().resolve()
    corp = Path(corpus_path).expanduser().resolve()
    flags = ['-m', str(model), '-ngl', str(int(gpu_layers)), *(extra_flags or [])]
    if not image:
        return [str(bin_path), *flags]
    mounts = []
    seen = set()
    for host_dir, mode in (
        (rt_dir, 'ro'),
        (model.parent, 'ro'),
        (corp.parent, 'ro'),
        (wd, 'rw'),
    ):
        key = str(host_dir)
        if key not in seen or mode == 'rw':
            seen.add(key)
            mounts.extend(['-v', f'{key}:{key}:{mode}'])
    cmd = ['docker', 'run', '--rm', '--ipc=host']
    if Path('/dev/dxg').exists():
        cmd.extend([
            '--device=/dev/dxg',
            '-e', 'HSA_ENABLE_DXG_DETECTION=1',
            '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
        ])
    elif Path('/dev/kfd').exists():
        cmd.extend(['--device=/dev/kfd', '--device=/dev/dri'])
    cmd.extend([
        '-e', f'LD_LIBRARY_PATH={rt_dir}:/opt/rocm/lib:/usr/lib/wsl/lib',
        *mounts,
        '--entrypoint', str(bin_path),
        image,
        *flags,
    ])
    return cmd


def cmd_quality_gate(config, state, args):
    """Run automated Tier 2 KLD (+ optional exact NIAH) quality gate between two runtimes."""
    from harness.quality import run_tier2_quality_gate
    profile = _select_runnable_profile(config, args.profile)
    pid = profile.get('profile_id') or args.profile
    model_path = Path(args.model or profile.get('fixture') or '').expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f'Model fixture not found: {model_path}')
    corpus_path = Path(args.corpus).expanduser().resolve()
    if not corpus_path.is_file():
        raise SystemExit(f'KLD corpus not found: {corpus_path}')

    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    work_dir = Path(args.output).expanduser().resolve() if args.output else (state / 'quality-gates' / f'{pid}-{ts}')
    work_dir.mkdir(parents=True, exist_ok=True)
    image = None if args.native else (args.image or profile.get('image') or (profile.get('baseline') or {}).get('image'))
    gpu_layers = int(args.gpu_layers if args.gpu_layers is not None else profile.get('gpu_layers', 99))
    extra_flags = list(args.extra_flag or [])
    if not extra_flags and profile.get('default_engine_flags'):
        for tok in profile['default_engine_flags']:
            extra_flags.append(str(tok))

    base_cmd = _build_perplexity_argv(
        args.baseline_runtime, model_path, work_dir, corpus_path,
        image=image, gpu_layers=gpu_layers, extra_flags=extra_flags,
    )
    cand_cmd = _build_perplexity_argv(
        args.candidate_runtime, model_path, work_dir, corpus_path,
        image=image, gpu_layers=gpu_layers, extra_flags=extra_flags,
    )
    res = run_tier2_quality_gate(
        baseline_perplexity_cmd=base_cmd,
        candidate_perplexity_cmd=cand_cmd,
        corpus_path=corpus_path,
        work_dir=work_dir,
        n_ctx=int(args.n_ctx),
        kld_mean_max=float(args.kld_max),
        top1_drop_pp_max=float(args.top1_drop_max),
        ppl_ratio_max=float(args.ppl_ratio_max),
    )
    kld = res.get('kld') or {}
    print(f"Quality gate [{pid}]: status={res['status']}  passed={res['passed']}")
    print(
        f"  kld_mean={kld.get('kld_mean')}  top1={kld.get('top1_agreement')}  "
        f"ppl_ratio={kld.get('ppl_ratio')}  chunks={(kld.get('receipt') or {}).get('completed_chunks')}  "
        f"scored_positions={(kld.get('receipt') or {}).get('scored_positions')}"
    )
    if kld.get('reasons'):
        print('  reasons:', '; '.join(kld['reasons']))
    if res.get('reason'):
        print('  error:', res['reason'])
    print(f"Result:  {work_dir / 'quality-gate-result.json'}")
    if not res.get('passed') and not args.no_fail:
        raise SystemExit(2)
    return res


def cmd_calibrate(db, config, args):
    """Queue an A/A baseline calibration job to populate/refresh noise-registry.json."""
    matched = _select_runnable_profile(config, args.profile)
    profile = dict(
        matched,
        calibrate=True,
        blocks=max(2, int(args.blocks)),
        quality_screen=False,
        tuning_sweep=None,
    )
    source_key = profile.get('watch')
    if not source_key:
        raise SystemExit('Profile lacks a concrete watch key for calibration')
    rev = profile['baseline']['revision']
    label = f'calibrate-{rev[:8]}-{int(time.time())}'
    release = {'revision': rev, 'label': label}
    identity = digest([rev, label])
    job = {'source': source_key, 'release': release, 'profile': profile}
    job_id = digest([source_key, identity, profile])
    with db:
        db.execute('INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?)',
                   (job_id, json.dumps(job), 'queued', time.time()))
    print(f'queued calibration {job_id[:8]}  {source_key}  {label} ({rev[:12]}, blocks={profile["blocks"]})')


def main():
    default_cfg, default_state = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=default_cfg)
    parser.add_argument('--state', type=Path, default=default_state)
    sub = parser.add_subparsers(dest='action', required=True)
    from harness import tracker
    tracker.register(sub)
    sub.add_parser('inventory', help='Scan local repos and HF cache into inventory.json')
    sub.add_parser('poll', help='Poll configured upstreams for new releases')
    p_work = sub.add_parser('work', help='Execute one queued benchmark job (standalone or via Labflow)')
    p_work.add_argument('--gpu', default=None, help='GPU slot/index for this worker (default: single shared GPU)')
    p_work.add_argument('--pause-server', action='store_true',
                        help='In standalone mode, safely pause and restore a detected Docker daily-driver server')

    sub.add_parser('recover', help='Restore a daily-driver server paused by standalone Autobench')

    p_status = sub.add_parser('status', help='Show summary counts and recent jobs')
    p_status.add_argument('--state', dest='state_filter',
                          choices=['queued', 'running', 'deferred', 'improved', 'regressed',
                                   'faster', 'slower', 'no_change', 'invalid', 'skipped',
                                   'inconclusive', 'blocked', 'failed', 'cancelled'])
    p_status.add_argument('--source', help='Filter by source substring')
    p_status.add_argument('--limit', type=int, default=30, help='Max rows to show (0 for all)')
    p_status.add_argument('--all', action='store_true', help='Show all matching jobs')

    p_show = sub.add_parser('show', help='Inspect one job by ID or unique prefix')
    p_show.add_argument('job', help='Job ID or unique prefix')

    p_cmp = sub.add_parser('compare', help='Compare metrics between two jobs side-by-side')
    p_cmp.add_argument('job_a', help='First job ID or unique prefix')
    p_cmp.add_argument('job_b', help='Second job ID or unique prefix')

    p_exp = sub.add_parser('export-recipe', help='Export a hardware-tagged JSON recipe for a completed job')
    p_exp.add_argument('job', help='Job ID or unique prefix')

    p_logs = sub.add_parser('logs', help='Show worker.log for a job by ID or unique prefix')
    p_logs.add_argument('job', help='Job ID or unique prefix')
    p_logs.add_argument('--tail', type=int, default=80, help='Number of trailing lines (0 for all)')
    p_logs.add_argument('-f', '--follow', action='store_true', help='Follow log output')

    p_systemd = sub.add_parser('install-systemd', help='Generate systemd user units for this checkout')
    p_systemd.add_argument('--dir', default='~/.config/systemd/user', help='Target unit directory')

    p_cancel = sub.add_parser('cancel', help='Cancel queued or deferred jobs')
    p_cancel.add_argument('jobs', nargs='*', help='Job ID prefixes')
    p_cancel.add_argument('--source', help='Cancel matching jobs for this source substring')
    p_cancel.add_argument('--state', dest='cancel_state', choices=['queued', 'deferred'], default='queued')

    p_retry = sub.add_parser('retry', help='Re-queue failed, cancelled, or deferred jobs')
    p_retry.add_argument('jobs', nargs='*', help='Job ID prefixes')
    p_retry.add_argument('--failed', action='store_true', help='Retry all failed jobs')
    p_retry.add_argument('--source', help='Filter by source substring')

    p_enqueue = sub.add_parser('enqueue', help='Queue a job for a runnable profile')
    p_enqueue.add_argument('profile', help='Substring matching a runnable profile')
    p_enqueue.add_argument('--baseline', action='store_true', help='Queue a pinned baseline repeatability run')
    p_enqueue.add_argument('--revision', help='Explicit 40-char commit SHA (defaults to latest observed)')
    p_enqueue.add_argument('--label', help='Optional label when supplying a baseline or unobserved revision')
    p_enqueue.add_argument('--tier', choices=['fast', 'full', 'short'], default=None,
                           help='Screening cadence tier override (fast: 4K/16K/32K, full: all lengths)')

    p_arena = sub.add_parser('arena', help='Run a counterbalanced cross-engine arena for a track')
    p_arena.add_argument('track', help='Track ID (e.g. track1_qwen35_36k, track2a_inkling2_q2kxl_32k)')
    p_arena.add_argument('--profiles', nargs='+', default=None, help='Explicit subset of profile_ids to pit head-to-head')
    p_arena.add_argument('--blocks', type=int, default=1, help='Number of mirrored counterbalanced blocks (default: 1)')
    p_arena.add_argument('--tier', choices=['fast', 'full', 'short'], default='fast', help='Screening tier (default: fast)')
    p_arena.add_argument('--decode-tokens', type=int, default=64, help='Decode tokens per probe (default: 64)')
    p_arena.add_argument('--dry-run', action='store_true', help='Print counterbalanced schedule without running GPU workloads')
    p_arena.add_argument('--skip-preflight', action='store_true', help='Skip 10s telemetry preflight gate')
    p_arena.add_argument('--no-leaderboard', action='store_true', help='Skip updating LEADERBOARD.md')
    p_arena.add_argument('--output', default=None, help='Custom output directory for arena results & cards')

    p_qg = sub.add_parser('quality-gate', help='Run automated Tier 2 KLD quality gate between two llama-perplexity runtimes')
    p_qg.add_argument('profile', help='Profile ID or substring supplying model & default flags')
    p_qg.add_argument('--baseline-runtime', required=True, help='Path to baseline llama-perplexity binary or directory')
    p_qg.add_argument('--candidate-runtime', required=True, help='Path to candidate llama-perplexity binary or directory')
    p_qg.add_argument('--model', default=None, help='Override GGUF model path')
    p_qg.add_argument('--corpus', default=str(Path(__file__).resolve().parent / 'suites' / 'kld-corpus.txt'),
                      help='Pinned held-out KLD corpus path')
    p_qg.add_argument('--n-ctx', type=int, default=512, help='Context chunk size for llama-perplexity (default: 512)')
    p_qg.add_argument('--kld-max', type=float, default=0.005, help='Max mean KLD threshold (default: 0.005)')
    p_qg.add_argument('--top1-drop-max', type=float, default=0.5, help='Max top-1 drop in pp (default: 0.5)')
    p_qg.add_argument('--ppl-ratio-max', type=float, default=1.005, help='Max PPL ratio (default: 1.005)')
    p_qg.add_argument('--image', default=None, help='Docker image for containerized execution')
    p_qg.add_argument('--native', action='store_true', help='Run llama-perplexity directly on host instead of Docker')
    p_qg.add_argument('--gpu-layers', type=int, default=None, help='GPU layers (-ngl)')
    p_qg.add_argument('--extra-flag', action='append', default=None, help='Extra flag passed to llama-perplexity')
    p_qg.add_argument('--output', default=None, help='Custom output directory for KLD receipt & result')
    p_qg.add_argument('--no-fail', action='store_true', help='Exit 0 even if quality gate fails')

    p_ab = sub.add_parser('ab', help='Run a standalone A/B screen between two refs on a local GGUF')
    p_ab.add_argument('old_ref', help='Baseline commit SHA or ref')
    p_ab.add_argument('new_ref', help='Candidate commit SHA or ref')
    p_ab.add_argument('--model', required=True, help='Path to local GGUF model')
    p_ab.add_argument('--suite', default='speed-128k', help='Suite name or path (default: speed-128k)')
    p_ab.add_argument('--repo', default='github.com/ggml-org/llama.cpp', help='Engine repository identifier')
    p_ab.add_argument('--backend', default='auto', choices=['auto', 'rocm', 'cuda', 'vulkan', 'metal'])
    p_ab.add_argument('--context-size', type=int, default=None)
    p_ab.add_argument('--gpu', default=None)
    p_ab.add_argument('--check-output', action='store_true',
                      help='Require exact native streamed text parity with a stable baseline')
    p_ab.add_argument('--blocks', type=int, choices=range(2, 7), default=2)
    p_ab.add_argument('--need-vram-mib', type=int, help='Minimum free MiB before display reserve')
    p_ab.add_argument('--output', default=None, help='Output directory for artifacts')
    p_ab.add_argument('--timeout', type=float, default=14400)
    p_ab.add_argument('--pause-server', action='store_true')
    p_ab.add_argument('--use-labflow', action='store_true')
    p_ab.add_argument('--baseline-bin', default=None, help='Path to native baseline llama-server binary (Docker-free: macOS/Windows/Linux)')
    p_ab.add_argument('--candidate-bin', default=None, help='Path to native candidate llama-server binary (Docker-free)')
    p_ab.add_argument('--adapter', nargs='+', default=None, help='Override adapter command')

    p_cal = sub.add_parser('calibrate', help='Queue an A/A calibration run to populate the noise registry')
    p_cal.add_argument('profile', help='Substring matching a runnable profile')
    p_cal.add_argument('--blocks', type=int, default=2, help='Number of ABBA blocks (default: 2)')

    p_releases = sub.add_parser('releases', help='List observed upstream releases')
    p_releases.add_argument('--source', help='Filter by source substring')

    p_profiles = sub.add_parser('profiles', help='List configured benchmark profiles')
    p_profiles.add_argument('--runnable', action='store_true', help='Only show profiles with a command')

    sub.add_parser('validate', help='Validate sources.toml profiles, templates, and paths')

    p_gc = sub.add_parser('gc', help='Reclaim scratch build dirs and enforce artifact cache budget')
    p_gc.add_argument('--prune-runs', action='store_true',
                      help='Delete leftover build trees and unpacked runtimes in completed runs')
    p_gc.add_argument('--max-artifact-gb', type=float, default=None,
                      help='LRU-evict unpinned cached GGUFs down to this size in GB')
    p_gc.add_argument('--include-pinned', action='store_true',
                      help='Allow evicting baseline-pinned artifacts too (they will re-stage if needed)')
    p_gc.add_argument('--dry-run', action='store_true', help='Report what would be removed without deleting')

    args = parser.parse_args()
    if args.action == 'tracker':
        return tracker.run(args)
    if args.action == 'ab':
        cmd_ab(args, state=args.state.expanduser().resolve())
        return
    if args.action == 'recover':
        res = recover_local(args.state.expanduser().resolve())
        print(res['message'])
        return
    config = load_config(args.config)
    if args.action == 'validate':
        issues = validate_config(config)
        runnable = sum(1 for p in config.get('profiles', []) if p.get('command'))
        if issues:
            for issue in issues:
                print('ERROR:', issue)
            raise SystemExit(1)
        print(f'OK: {len(config.get("profiles", []))} profiles ({runnable} runnable), 0 errors.')
        return
    state = args.state.expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True)
    if args.action == 'arena':
        cmd_arena(config, state, args)
        return
    if args.action == 'quality-gate':
        cmd_quality_gate(config, state, args)
        return
    inventory_file = state / 'inventory.json'
    stale_inventory = not inventory_file.exists() or time.time() - inventory_file.stat().st_mtime > 86400
    if args.action == 'inventory' or (args.action == 'poll' and stale_inventory):
        inventory = discover(config)
        write(inventory_file, inventory)
        print(f'{len(inventory["sources"])} sources, '
              f'{len(inventory["unresolved_artifacts"])} unresolved artifacts')
    with open_db(state / 'state.sqlite') as db:
        if args.action == 'poll':
            with (state / 'poll.lock').open('a+') as lock:
                acquire_file_lock(lock, blocking=True)
                errors = poll(db, config, json.loads(inventory_file.read_text()))
                write(state / 'poll-errors.json', errors)
                print(f'Poll completed with {len(errors)} source errors')
        elif args.action == 'work':
            run_job(db, state, gpu=args.gpu, pause_server=args.pause_server)
        elif args.action == 'recover':
            res = recover_local(state)
            print(res['message'])
        elif args.action == 'releases':
            for source, payload in db.execute('SELECT source, payload FROM releases ORDER BY source'):
                if args.source and args.source.casefold() not in source.casefold():
                    continue
                release = json.loads(payload)
                print(source, release['label'], release['revision'], release['url'])
        elif args.action == 'profiles':
            for profile in config.get('profiles', []):
                if args.runnable and not profile.get('command'):
                    continue
                source = profile.get('watch', profile['source'])
                status = 'runnable' if profile.get('command') else 'pending'
                if profile.get("history"):
                    status += " (historical baseline)"
                print(f'{status}\t{source}\t{profile.get("workload", "configured adapter")}\t'
                      f'{profile.get("requires", "")}')
        elif args.action == 'status':
            args.state = args.state_filter
            cmd_status(db, state, args)
        elif args.action == 'show':
            cmd_show(db, state, args)
        elif args.action == 'compare':
            cmd_compare(db, state, args)
        elif args.action == 'export-recipe':
            cmd_export_recipe(db, state, args)
        elif args.action == 'logs':
            cmd_logs(db, state, args)
        elif args.action == 'install-systemd':
            cmd_install_systemd(args)
        elif args.action == 'cancel':
            args.state = args.cancel_state
            cmd_cancel(db, args)
        elif args.action == 'retry':
            cmd_retry(db, args)
        elif args.action == 'enqueue':
            cmd_enqueue(db, config, args)
        elif args.action == 'calibrate':
            cmd_calibrate(db, config, args)
        elif args.action == 'gc':
            if not args.prune_runs and args.max_artifact_gb is None:
                args.prune_runs = True
            cmd_gc(db, state, config, args)


if __name__ == '__main__':
    main()
