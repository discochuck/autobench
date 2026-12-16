"""Read-only import and conservative release decisions for a personal installation."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import tempfile

from harness.history import ProfileHistory


METRICS = ('decode', 'prefill', 'ttft')
FILES = ('recipe.json', 'summary.json', 'result.json', 'lease.json', 'preflight.json', 'job.json')
ARTIFACTS = ('REPORT.md', 'VERDICT.md', 'report.html', 'benchmark.png', 'benchmark.svg',
             'benchmark-metrics.json', 'worker.log', 'build.log', 'quality.json', *FILES)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def valid(value, size):
    return isinstance(value, str) and bool(re.fullmatch(f'[a-f0-9]{{{size}}}', value))


def known(value):
    return bool(value) and not str(value).lower().startswith(('unknown', 'unavailable'))


def identity(recipe, result):
    subject = recipe.get('subject') or {}
    a, b = [subject.get(k) or {} for k in ('baseline', 'candidate')]
    old, new = [arm.get('engine') or {} for arm in (a, b)]
    weights = [(arm.get('model') or {}).get('sha256') for arm in (a, b)]
    env = recipe.get('environment') or {}
    gpu = env.get('gpu') or {}
    cfg = recipe.get('config') or {}
    work = recipe.get('workload') or {}
    build = [(arm.get('build') or {}).get('cmake_flags') for arm in (old, new)]
    samples = result.get('samples') or []
    sources = sorted({(s['metric'], s.get('source')) for s in samples if s.get('metric') in METRICS})
    key = dict(source=recipe.get('source'), installed=recipe.get('baseline_revision'),
               binary=old.get('binary_sha256'), model=weights[0], backend=recipe.get('backend'),
               gpu=gpu.get('name'), driver=gpu.get('driver_version'), platform=env.get('platform_kind'),
               cpu=env.get('cpu'), os_build=env.get('os_build') if env.get('platform_kind') in ('windows','wsl') else env.get('kernel'),
               kernel=env.get('kernel'), window=work.get('context_size'), lengths=work.get('lengths'),
               decode=work.get('context_decode_tokens'), prompts=work.get('prompt_sha256'),
               build=build[0], effective=cfg.get('effective'), sampling=cfg.get('sampling'), timing=sources)
    issue = None
    if not recipe:
        issue = 'Legacy attempt without a recipe'
    elif weights[0] != weights[1]:
        issue = 'Different model weights'
    elif not all(valid(x, 40) for x in (key['installed'], recipe.get('revision'))) or any(
            arm.get('commit_sha') != recipe[k] for arm, k in ((old, 'baseline_revision'), (new, 'revision'))):
        issue = 'Unverified engine commits'
    elif not all(valid(x, 64) for x in (*weights, key['binary'], new.get('binary_sha256'))):
        issue = 'Missing binary or model hash'
    elif (key['installed'] == recipe['revision']) != (key['binary'] == new['binary_sha256']):
        issue = 'Inconsistent binary identity'
    elif subject.get('recipe_matched') is not True or build[0] != build[1]:
        issue = 'Build settings unverified or different'
    elif cfg.get('effective_match') is not True or cfg.get('effective') != cfg.get('baseline_effective'):
        issue = 'Effective settings unverified or different'
    elif not all(map(known, key.values())) or not valid(key['prompts'], 64) or any(not v for _, v in sources):
        issue = 'Incomplete environment, workload or timing identity'
    elif {name for name, _ in sources} != set(METRICS) or len(sources) != len(METRICS):
        issue = 'Missing or mixed timing sources'
    elif key['effective'].get('n_ctx') != key['window'] or work.get('cache_prompt') is not False:
        issue = 'Unverified context or cache policy'
    if not issue:
        for row in recipe.get('summary') or []:
            if row.get('metric') not in METRICS or row.get('length') is None:
                continue
            for role in ('baseline', 'candidate'):
                group = [s for s in samples if s.get('metric') == row['metric']
                         and s.get('length') == row['length'] and s.get('arm') == role]
                stats = row.get(role) or {}
                if (len(group) != stats.get('n_samples')
                        or len({s.get('launch') for s in group}) != stats.get('n_launches')
                        or any(s.get('cache_n') != 0 or s.get('prompt_n') != row['length']
                               or s.get('predicted_n') != key['decode'] for s in group)):
                    issue = 'Raw samples disagree with the workload or reported counts'
    return key, issue


def quality_status(quality):
    def check(q):
        if not q or q.get('status') in ('not_measured', 'unavailable'):
            return None
        if type(q.get('passed')) is bool:
            return q['passed']
        if q.get('scored', 0) > 0:
            from adapters.benchmark_workloads import quality_suite_passed
            return quality_suite_passed(q)
    a, b = [check((quality or {}).get(k)) for k in ('baseline', 'candidate')]
    if a is True and b is not None:
        return 'passed' if b else 'failed'
    return 'unknown'


def read_attempt(folder, job_id, queue):
    data = {}
    for name in FILES:
        path = folder / name
        if path.is_file():
            data[name] = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(data[name], dict):
                raise ValueError(f'Invalid {name}')
    r, s = data.get('recipe.json', {}), data.get('summary.json', {})
    result = data.get('result.json') or s.get('result') or {}
    job = s.get('job') or data.get('job.json') or {}
    profile = job.get('profile') or {}
    release = job.get('release') or {}
    job_id = r.get('job_id') or job_id
    source = r.get('source') or job.get('source')
    if not isinstance(source, str) or not source:
        raise ValueError('Missing release source')
    rev = r.get('revision') or release.get('revision')
    base = r.get('baseline_revision') or (profile.get('baseline') or {}).get('revision')
    key, issue = identity(r, result)
    verdict = r.get('verdict') or result.get('verdict_block') or {}
    overall = verdict.get('overall') if isinstance(verdict, dict) else verdict
    status = s.get('status') or overall or 'incomplete'
    if result.get('summary') and r.get('summary') != result['summary']:
        issue = 'Recipe and statistical summary disagree'
    if overall and status != overall:
        issue = 'Conflicting result and attempt status'
    if r and job and (rev != release.get('revision') or source != job.get('source') or
                      base != (profile.get('baseline') or {}).get('revision')):
        issue = 'Recipe and job identities disagree'
    lease = r.get('lease') or s.get('lease') or {}
    lf = data.get('lease.json') or lease.get('labflow') or lease
    restore = lf.get('restore') or {}
    pre = data.get('preflight.json') or r.get('preflight') or s.get('preflight') or {}
    contention = r.get('contention') or {}
    blocked = (status == 'blocked' or pre.get('decision') == 'refuse' or restore.get('error')
               or restore.get('health_ok') is False or restore.get('canary_ok') is False
               or lf.get('recovery_pending') or (result.get('headroom') or {}).get('candidate') is False)
    links = [folder / x for x in ARTIFACTS]
    links.extend(sorted((folder / 'cards').glob('*/benchmark*')))
    links.extend(sorted(folder.glob('*.log')))
    links = {str(p.relative_to(folder)): p.resolve().as_uri() for p in links
             if p.is_file() and p.resolve().is_relative_to(folder) and p.suffix in
             ('.log', '.json', '.md', '.html', '.svg', '.png')}
    stamp = int(folder.name)/1e9 if re.fullmatch(r'\d{19}', folder.name) else (
        folder / next(iter(data))).stat().st_mtime
    date = datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec='microseconds')
    rows = r.get('summary') or result.get('summary') or []
    legacy = result.get('metrics') or {}
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError('Malformed statistical rows')
    for value in (rev, base, status, r.get('release'), release.get('label')):
        if value is not None and not isinstance(value, str):
            raise ValueError('Invalid revision, label or status')
    if not isinstance(key['lengths'] or [], list) or not all(type(n) is int and n > 0 for n in key['lengths'] or []):
        raise ValueError('Invalid workload lengths')
    for row in rows:
        if not isinstance(row.get('metric'), str) or type(row.get('length')) not in (int, type(None)):
            raise ValueError('Invalid metric or input length')
    if not isinstance(((r.get('quality') or {}).get('baseline') or {}).get('check'), (str, type(None))):
        raise ValueError('Invalid quality check')
    if not isinstance(contention.get('warnings') or [], list):
        raise ValueError('Invalid contention warnings')
    return dict(id=digest([source, job_id, str(folder)]), job=job_id, queue=queue.get(job_id),
                files=digest(release['files']) if release.get('files') else None,
                hash=digest(data), date=date, source=source, revision=rev, baseline=base,
                label=r.get('release') or release.get('label') or rev or 'Unknown', status=status,
                signature=digest(key), identity=key, issue=issue, blocked=bool(blocked),
                candidate=(((r.get('subject') or {}).get('candidate') or {}).get('engine') or {}).get('binary_sha256'),
                reason=s.get('error') or result.get('reason') or '', rows=rows, links=links,
                window=key['window'] or profile.get('context_size'), preflight=pre,
                quality_check=((r.get('quality') or {}).get('baseline') or {}).get('check'),
                quality=quality_status(r.get('quality')), warnings=contention.get('warnings') or [],
                invalid=contention.get('invalid') is not False, restore=restore, wait=lf.get('wait_s'),
                metrics={k:v for k,v in legacy.items() if isinstance(v, dict)} if not rows else {},
                evidence=digest(result.get('samples') or rows))


def scan(roots):
    folders, errors, attempts, releases = {}, [], [], {}
    pending = False
    for root in roots:
        root = root.expanduser().resolve()
        queue = {}
        db = root / 'state.sqlite'
        if db.is_file():
            try:
                with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
                    queue = dict(conn.execute('SELECT id,state FROM jobs'))
                    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='releases'").fetchone():
                        for source, payload in conn.execute('SELECT source,payload FROM releases'):
                            try:
                                release = json.loads(payload)
                                rev = release['revision']
                                if not isinstance(rev, str) or not isinstance(source, str):
                                    raise ValueError('Invalid source or revision')
                                label = str(release.get('label') or rev[:12])
                                files = digest(release['files']) if release.get('files') else None
                                releases[source, rev, label, files] = dict(source=source, revision=rev, label=label, files=files,
                                    published=str(release.get('published') or ''))
                            except (KeyError, TypeError, ValueError) as exc:
                                errors.append(f'{db} · {source}: {exc}')
            except sqlite3.Error as exc:
                errors.append(f'{db}: {exc}')
        pending |= (root / 'autobench-recovery.json').exists()
        if not root.is_dir():
            errors.append(f'Missing directory: {root}')
            continue
        for pattern in ('runs/*/*', 'ab/*', '*', '.'):
            for folder in ([root] if pattern == '.' else root.glob(pattern)):
                if folder.is_dir() and any((folder / n).is_file() for n in FILES[:3]):
                    folders.setdefault(folder.resolve(), (folder.parent.name if pattern == 'runs/*/*' else None, queue))
    for path, (job, queue) in folders.items():
        try:
            attempts.append(read_attempt(path, job, queue))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            errors.append(f'{path}: {exc}')
    attempts.sort(key=lambda a: (a['date'], a['id']))
    latest = {(a['source'], a['revision'], a['files']): a for a in attempts}
    for item in releases.values():
        last = latest.get((item['source'], item['revision'], item['files']))
        item['attempt'] = last['id'] if last else None
    catalog = sorted(releases.values(), key=lambda r: (r['published'], r['source'], r['label']), reverse=True)
    return attempts, errors, pending, catalog


def complete(row):
    def numeric(v):
        return type(v) in (int, float) and math.isfinite(v)
    return (row.get('sigma_source') in ('registry', 'bootstrap')
            and row.get('status') in ('faster', 'slower', 'no_change')
            and all(numeric(row.get(k)) for k in ('ratio', 'ci_low', 'ci_high', 'mde', 'delta_threshold'))
            and 0 < row['ci_low'] <= row['ci_high'] and row['ratio'] > 0
            and all(isinstance(row.get(k), dict)
                    and all(numeric(row[k].get(f)) for f in ('median', 'iqr', 'n_launches', 'n_samples'))
                    and row[k]['n_samples'] >= row[k]['n_launches'] >= 2 for k in ('baseline', 'candidate')))


def assess(a, pin, confirmations):
    if a['blocked']:
        return 'Blocked', 'Resolve memory or server recovery before retrying.'
    if a['issue'] or not pin:
        return 'Retest', a['issue'] or 'Pin the installed baseline to enable decisions.'
    if pin['signature'] != a['signature']:
        return 'Retest', 'Outside the pinned build, model or environment.'
    if a['invalid'] or a['warnings']:
        return 'Retest', 'Resolve contention or missing telemetry.'
    if a['status'] not in ('faster', 'slower', 'no_change'):
        return 'Retest', 'Run a clean calibrated comparison.'
    required = {(metric, length) for metric in METRICS for length in pin['lengths']}
    rows = {(r.get('metric'), r.get('length')): r for r in a['rows']}
    if len(rows) != len(a['rows']) or any(not complete(rows.get(k, {})) for k in required):
        return 'Retest', 'Missing, inconclusive or uncalibrated measurements.'
    if a['quality'] == 'failed':
        return 'Hold', 'Candidate failed the recorded quality check.'
    if a['status'] == 'slower' or any(rows[k]['status'] == 'slower' for k in required):
        return 'Hold', 'A required measurement regressed.'
    if rows[('decode', pin['primary'])]['status'] != 'faster':
        return 'Hold', 'No practical decode gain at the target length.'
    if a['status'] != 'faster':
        return 'Retest', 'Overall verdict disagrees with the target gain.'
    if a['preflight'].get('decision') != 'allow':
        return 'Retest', 'Verify GPU memory headroom.'
    if a['quality'] != 'passed':
        return 'Check quality', 'Run matched quality checks before upgrading.'
    if a['evidence'] in confirmations:
        return 'Retest', 'Duplicate samples cannot confirm a result.'
    confirmations.add(a['evidence'])
    if len(confirmations) < 2:
        return 'Retest', 'Repeat this comparison to confirm the gain.'
    return 'Upgrade candidate', 'Two independent comparisons passed. Review before installing.'


def decide(attempts, pin, pending):
    confirmations = {}
    latest = {}
    for a in attempts:
        group = (a['signature'], a['revision'], a['candidate'], a['quality_check'])
        seen = confirmations.setdefault(group, set())
        if pending:
            decision, note = 'Blocked', 'Resolve pending Autobench or Labflow recovery before benchmarking.'
        elif a['baseline'] and a['baseline'] == a['revision'] and not a['blocked'] and a['status'] == 'inconclusive':
            decision, note = 'Calibration', 'Same-build noise measurement.'
        else:
            decision, note = assess(a, pin, seen)
        if decision in ('Hold', 'Blocked'):
            seen.clear()
        a.update(decision=decision, note=note, confirmations=len(seen))
        if pin and a['signature'] == pin['signature'] and decision in ('Hold', 'Check quality', 'Upgrade candidate'):
            latest[a['revision']] = a
    return list(latest.values())


def run(args):
    from harness.tracker_page import render
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.profile):
        raise SystemExit('Use letters, numbers, underscores or dashes in profile names.')
    state = args.state.expanduser().resolve()
    out = state / 'tracker' / args.profile
    settings = out / 'profile.json'
    config = json.loads(settings.read_text()) if settings.is_file() else {}
    roots = list(dict.fromkeys(config.get('imports', []) + [str(p.expanduser().resolve()) for p in args.paths]))
    attempts, errors, pending, catalog = scan([*([state] if state.is_dir() else []), *map(Path, roots)])
    labflow = config.get('labflow_state')
    if getattr(args, 'labflow_state', None):
        labflow = str(args.labflow_state.expanduser().resolve())
    if labflow:
        root = Path(labflow)
        if not root.is_dir():
            raise SystemExit('Cannot verify the configured Labflow state directory')
        if (root / 'recovery.json').exists() or any(root.glob('gpu-*/recovery.json')):
            pending = True
    pin = config.get('pin')
    if args.pin:
        target = args.pin.expanduser().resolve()
        match = next((a for a in attempts if a['links'].get('recipe.json') == target.as_uri()), None)
        if not match or match['issue']:
            raise SystemExit('Pin requires an imported, fully identified baseline recipe. '
                             + (match['issue'] if match else 'Use --import to include its directory.'))
        key = match['identity']
        lengths = key['lengths']
        counts = Counter(r.get('length') for a in attempts if a['signature'] == match['signature']
                         for r in a['rows'] if r.get('metric') == 'decode' and r.get('length') in lengths)
        primary = args.primary or max(lengths, key=lambda n: counts[n])
        if not lengths or primary not in lengths:
            raise SystemExit('The requested primary length is absent from this workload.')
        pin = dict(signature=match['signature'], installed=key['installed'], source=match['source'],
                   model=key['model'], gpu=key['gpu'], backend=key['backend'], lengths=lengths, primary=primary)
    elif args.primary:
        raise SystemExit('Set --primary when specifying --pin.')
    accepted = decide(attempts, pin, pending)
    index = dict(version=1, profile=args.profile, releases=catalog, pin=pin, pending=pending, errors=errors,
                 attempts=attempts[::-1], last_valid=[a['id'] for a in accepted])
    if pin:
        history = ProfileHistory()
        canaries = []
        for a in attempts:
            if a['signature'] != pin['signature'] or a['decision'] != 'Calibration' or a['invalid'] or a['warnings']:
                continue
            for row in a['rows']:
                if row.get('metric') == 'decode' and row.get('length') == pin['primary']:
                    median = (row.get('baseline') or {}).get('median')
                    if type(median) in (float, int) and median > 0:
                        canaries.append(history.record_aa_canary(metric='decode', absolute_median=median))
        if len(canaries) >= 3:
            index['noise'] = canaries[-1]['environment_drift_alarm']
        for a in sorted(accepted, key=lambda x: x['date']):
            row = next(r for r in a['rows'] if r['metric'] == 'decode' and r['length'] == pin['primary'])
            history.record_release(revision=a['revision'], label=a['label'], anchor_revision=pin['installed'],
                                   metrics_ratio_vs_anchor={'decode': row['ratio']})
        if len(accepted) >= 3:
            index['drift'] = history.cusum_alarms()['decode']
    page = render(index)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in [('profile.json', json.dumps(dict(imports=roots, pin=pin, labflow_state=labflow), indent=2)),
                          ('index.json', json.dumps(index, indent=2, allow_nan=False)), ('index.html', page)]:
        with tempfile.NamedTemporaryFile('w', dir=out, encoding='utf-8', delete=False) as f:
            f.write(content)
        Path(f.name).replace(out / name)
    print(f'{len(catalog)} observed releases, {len(attempts)} attempts, {len(accepted)} evaluated releases, {len(errors)} import errors')
    print(out / 'index.html')


def register(sub):
    tracker = sub.add_parser('tracker', help='Build an offline personal release dashboard')
    build = tracker.add_subparsers(dest='operation', required=True).add_parser('build')
    build.add_argument('--profile', default='daily')
    build.add_argument('--import', type=Path, dest='paths', action='append', default=[],
                       help='Remember an additional state, attempts or run directory')
    build.add_argument('--labflow-state', type=Path, help='Also check Labflow recovery markers in this directory')
    build.add_argument('--pin', type=Path, help='Select the installed baseline from this recipe.json')
    build.add_argument('--primary', type=int, help='Primary populated input length for decode')
