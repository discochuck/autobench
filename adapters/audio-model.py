"""Screen pinned speech revisions with a local CPU runtime and fixed fixtures."""

import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import wave

from benchmark_workloads import word_error_rate
from harness.screen import schedule, summarize

SENTENCE = 'The quick brown fox jumps over the lazy dog.'


def prepare(job, output):
    from huggingface_hub import snapshot_download

    profile = job['profile']
    repo = job['source'].split('/', 1)[1]
    revisions = {'baseline': profile['baseline']['revision'], 'candidate': job['release']['revision']}
    snapshots = {}
    for label, revision in revisions.items():
        local = profile['baseline'].get('local_path')
        if revision == revisions['baseline'] and local and Path(local).is_dir():
            snapshot = Path(local)
        else:
            snapshot = Path(snapshot_download(repo, revision=revision,
                                              allow_patterns=profile['artifact_files']))

        if snapshot.name != revision:
            raise ValueError('Downloaded snapshot does not match the requested revision')
        if any(not (snapshot / name).is_file() for name in profile['artifact_files']):
            raise ValueError(f'Incomplete {label} audio snapshot')
        staging = output / f'{label}-snapshot'
        staging.mkdir()
        for name in profile['artifact_files']:
            (staging / name).symlink_to((snapshot / name).resolve(strict=True))
        snapshots[label] = str(staging)
    (output / 'snapshots.json').write_text(json.dumps(snapshots, indent=2) + '\n')


def transcribe(path, fixture, repeats=3, *, threads=4):
    import numpy as np
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    with wave.open(str(fixture)) as audio:
        if audio.getsampwidth() != 2:
            raise ValueError('Transcription fixture must be 16-bit PCM')
        sample_rate = audio.getframerate()
        seconds = audio.getnframes() / sample_rate
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2')
        mono = pcm.reshape(-1, audio.getnchannels()).mean(axis=1, dtype=np.float32) / 32768
    waveform = resample_poly(mono, 16000, sample_rate)
    start = time.perf_counter()
    model = WhisperModel(path, device='cpu', compute_type='int8', cpu_threads=threads)
    startup = time.perf_counter() - start
    rows = []
    for _ in range(repeats):
        started = time.perf_counter()
        segments, _ = model.transcribe(waveform, language='en', beam_size=1)
        transcript = ' '.join(segment.text.strip() for segment in segments).strip()
        elapsed = time.perf_counter() - started
        if not transcript:
            raise ValueError('Empty transcript')
        rows.append({'rtf': elapsed / seconds, 'transcript': transcript})
    return dict(startup_seconds=startup, samples=rows)


def run(job, output):
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('GPU lease required (AUTOBENCH_LEASE)')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    paths = json.loads((output / 'snapshots.json').read_text())
    profile = job['profile']
    if profile['audio_task'] != 'transcription':
        raise ValueError('Only transcription is configured in this adapter')
    design = schedule(profile)
    evidence, samples = [], []
    reference = Path(profile['reference_transcript']).read_text() if profile.get('reference_transcript') else None
    wers = {'baseline': [], 'candidate': []}
    for item in design['schedule']:
        arm = item['arm']
        result = transcribe(paths[arm], Path(profile['fixture']))
        for rep, row in enumerate(result['samples'], 1):
            if reference is not None:
                row['word_error_rate'] = word_error_rate(reference, row['transcript'])
                wers[arm].append(row['word_error_rate'])
            samples.append(dict(item, rep=rep, metric='rtf', length=None, unit='RTF',
                                value=row['rtf'], source='wall_clock'))
        evidence.append(dict(item, **result))
        (output / 'audio-samples.json').write_text(json.dumps(evidence, indent=2) + '\n')
        gc.collect()
    receipt = summarize(design, samples, [], [])
    if reference is not None:
        medians = {arm: statistics.median(values) for arm, values in wers.items()}
        receipt['quality'] = {'wer': medians}
        receipt['quality_regressed'] = medians['candidate'] - medians['baseline'] > 0.02
        receipt['metrics']['Word error rate (%)'] = {
            'baseline': 100 * medians['baseline'], 'matched': 100 * medians['candidate']}
    (output / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'grade-synthesis':
        _, model, report, *files = sys.argv[1:]
        rows = []
        for filename in files:
            checked = transcribe(model, Path(filename), repeats=1)['samples'][0]
            checked['word_error_rate'] = word_error_rate(SENTENCE, checked['transcript'])
            checked['file'] = filename
            rows.append(checked)
        Path(report).write_text(json.dumps(rows, indent=2) + '\n')
    else:
        action, job_path, run_dir = sys.argv[1:]
        {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), Path(run_dir))
