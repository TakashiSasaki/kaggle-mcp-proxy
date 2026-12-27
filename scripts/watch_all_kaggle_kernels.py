#!/usr/bin/env python3
"""Observe latest scheduler states for the authenticated user's notebooks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def save(path, state):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.state-')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(state, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def parse_json_list(stdout):
    text = stdout.strip()
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        lines = text.splitlines()
        while lines and (not lines[0].strip() or lines[0].lstrip().lower().startswith('warning:')):
            lines.pop(0)
        trimmed = '\n'.join(lines).lstrip()
        if not trimmed.startswith('['):
            raise
        items = json.loads(trimmed)
    if not isinstance(items, list):
        raise ValueError('unexpected notebook list response')
    return items


def list_kernels(kaggle):
    refs = []
    for page in range(1, 1001):
        r = subprocess.run([kaggle, 'kernels', 'list', '--mine', '--page-size', '200', '--page', str(page), '--format', 'json'], capture_output=True, text=True, timeout=90, check=True)
        if r.stdout.strip() == 'Not found' and page > 1:
            break
        items = parse_json_list(r.stdout)
        for item in items:
            ref = item.get('ref')
            if not ref:
                print('Notebook reference hidden; entry cannot be monitored', file=sys.stderr)
                continue
            if not isinstance(ref, str) or not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', ref):
                raise ValueError('invalid notebook reference')
            refs.append(ref)
        if len(items) < 200:
            break
    else:
        raise ValueError('notebook pagination limit reached')
    return list(dict.fromkeys(refs))


def get_status(kaggle, ref):
    try:
        r = subprocess.run([kaggle, 'kernels', 'status', ref], capture_output=True, text=True, timeout=90, check=True)
        match = re.search(r'KernelWorkerStatus\.([A-Z_]+)', r.stdout)
        if not match:
            raise ValueError('unrecognized status')
        return ref, match.group(1)
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f'{ref}: status unavailable ({type(exc).__name__})', file=sys.stderr)
        return ref, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--kaggle', default=str(Path.home() / '.local/bin/kaggle'))
    args = p.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(str(args.state) + '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(args.state.read_text()) if args.state.exists() else {'initialized': False, 'jobs': {}}
        refs = list_kernels(args.kaggle)
        with ThreadPoolExecutor(max_workers=5) as pool:
            observations = list(pool.map(lambda ref: get_status(args.kaggle, ref), refs))
        changes = []
        for ref, status in observations:
            if status is None:
                continue
            previous = state['jobs'].get(ref)
            if state['initialized'] and previous != status:
                changes.append(f'{ref}: {previous or "new"} → {status}')
            if not state['initialized'] or previous == status:
                state['jobs'][ref] = status
        # Preserve unknowns on partial failures and avoid notifying them as new on next check.
        state['initialized'] = True
        print(f'Observed {sum(s is not None for _, s in observations)}/{len(refs)} notebooks; {len(changes)} changes', flush=True)
        for change in changes:
            # Store state before attempting delivery; unknown delivery is never replayed.
            ref, transition = change.split(': ', 1)
            state['jobs'][ref] = transition.rsplit(' → ', 1)[1]
            state['delivery'] = {'change': change, 'status': 'attempted; outcome unknown'}
            save(args.state, state)
            sender = Path(__file__).with_name('telegram_send_message.py')
            message = 'Kaggle notebook status: ' + change + '\nScheduler status does not establish application success.'
            try:
                result = subprocess.run([sys.executable, str(sender), message], timeout=45)
                state['delivery']['status'] = 'sent' if result.returncode == 0 else f'failed or unknown (exit {result.returncode}); not retried'
            except subprocess.SubprocessError:
                state['delivery']['status'] = 'unknown; not retried'
            save(args.state, state)
        save(args.state, state)

if __name__ == '__main__':
    main()
