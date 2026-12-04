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

from benchmark_workloads import judge_audio_screen, word_error_rate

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


def synthesize(path, destination, *, threads=4, repeats=3):
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    torch.set_num_threads(threads)
    start = time.perf_counter()
    model = VoxCPM.from_pretrained(path, local_files_only=True, load_denoiser=False,
                                   optimize=False, device='cpu')
    startup = time.perf_counter() - start
    rate = model.tts_model.sample_rate
    rows = []
    for index in range(repeats):
        torch.manual_seed(42 + index)
        started = time.perf_counter()
        stream = model.generate_streaming(text=SENTENCE)
        try:
            first = next(stream)
            latency = time.perf_counter() - started
            audio = np.concatenate([first, *stream])
        finally:
            stream.close()
        elapsed = time.perf_counter() - started
        if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError('Invalid generated audio')
        sf.write(destination / f'sample-{index}.wav', audio, rate)
        rows.append({'rtf': elapsed / (audio.size / rate), 'first_audio_seconds': latency})
    return dict(startup_seconds=startup, samples=rows)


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
    if not os.environ.get('LABFLOW_JOB'):
        raise RuntimeError('Labflow reservation is required')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    paths = json.loads((output / 'snapshots.json').read_text())
    profile = job['profile']
    evidence = []
    for index, label in enumerate(('baseline', 'candidate', 'baseline')):
        if profile['audio_task'] == 'synthesis':
            destination = output / f'audio-{index}'
            destination.mkdir()
            result = synthesize(paths[label], destination)
        else:
            result = transcribe(paths[label], Path(profile['fixture']))
            if transcript := profile.get('reference_transcript'):
                reference = Path(transcript).read_text()
                for row in result['samples']:
                    row['word_error_rate'] = word_error_rate(reference, row['transcript'])
        evidence.append({'label': label, **result})
        (output / 'audio-samples.json').write_text(json.dumps(evidence, indent=2) + '\n')
        gc.collect()
    controls = evidence[0]['samples'] + evidence[2]['samples']
    matched = evidence[1]['samples']
    metrics = {'Real-time factor': {'baseline': statistics.median(row['rtf'] for row in controls),
                                    'matched': statistics.median(row['rtf'] for row in matched)}}
    if profile['audio_task'] == 'synthesis':
        metrics['First audio (s)'] = {'baseline': statistics.median(row['first_audio_seconds'] for row in controls),
                                     'matched': statistics.median(row['first_audio_seconds'] for row in matched)}
    before_wer = candidate_wer = after_wer = None
    if all('word_error_rate' in row for row in controls + matched):
        before_wer = statistics.median(row['word_error_rate'] for row in evidence[0]['samples'])
        candidate_wer = statistics.median(row['word_error_rate'] for row in evidence[1]['samples'])
        after_wer = statistics.median(row['word_error_rate'] for row in evidence[2]['samples'])
        metrics['Word error rate (%)'] = {
            'baseline': 100 * statistics.median(row['word_error_rate'] for row in controls),
            'matched': 100 * candidate_wer,
        }
    quality = None
    if grader := profile.get('asr_grader'):
        quality = {}
        for index in range(len(evidence)):
            audio_files = sorted((output / f'audio-{index}').glob('sample-*.wav'))
            report = output / f'asr-grade-{index}.json'
            subprocess.run([grader['python'], __file__, 'grade-synthesis', grader['model'],
                            str(report), *map(str, audio_files)], check=True, timeout=180)
            quality[evidence[index]['label'] + '-' + str(index)] = json.loads(report.read_text())
        groups = list(quality.values())
        before_wer = statistics.median(row['word_error_rate'] for row in groups[0])
        candidate_wer = statistics.median(row['word_error_rate'] for row in groups[1])
        after_wer = statistics.median(row['word_error_rate'] for row in groups[2])
        metrics['ASR word error rate (%)'] = {
            'baseline': 100 * statistics.median(row['word_error_rate'] for row in groups[0] + groups[2]),
            'matched': 100 * candidate_wer,
        }
    same_revision = job['release']['revision'] == profile['baseline']['revision']
    verdict, reason, verdict_details = judge_audio_screen(
        evidence[0]['samples'], evidence[1]['samples'], evidence[2]['samples'],
        same_revision=same_revision, audio_task=profile['audio_task'],
        before_wer=before_wer, candidate_wer=candidate_wer, after_wer=after_wer,
    )
    receipt = {'verdict': verdict, 'metrics': metrics, 'asr_intelligibility': quality,
               'reason': reason, 'verdict_details': verdict_details}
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
