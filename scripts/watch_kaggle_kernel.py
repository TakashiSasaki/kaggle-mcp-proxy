#!/usr/bin/env python3
"""Monitor one existing Kaggle kernel and notify on start or terminal status."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED'}

def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.state-')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kernel', required=True)
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--kaggle', default=str(Path.home() / '.local/bin/kaggle'))
    args = p.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(str(args.state) + '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(args.state.read_text()) if args.state.exists() else {'kernel': args.kernel, 'notified': []}
        if state['kernel'] != args.kernel:
            raise ValueError('state belongs to another kernel')
        if state.get('terminal'):
            return
        result = subprocess.run([args.kaggle, 'kernels', 'status', args.kernel], capture_output=True, text=True, timeout=90, check=True)
        match = re.search(r'KernelWorkerStatus\.([A-Z_]+)', result.stdout)
        if not match:
            raise ValueError('unrecognized Kaggle status response')
        status = match.group(1)
        print('scheduler status:', status, flush=True)
        kind = 'started' if status == 'RUNNING' else 'terminal' if status in TERMINAL else None
        if kind and kind not in state['notified']:
            # Persist before sending: transport failure can mean delivered, so do not resend.
            state['notified'].append(kind)
            state['last_status'] = status
            if kind == 'terminal':
                state['terminal'] = True
            state['delivery'] = 'attempted; outcome unknown until recorded'
            save(args.state, state)
            message = f'Kaggle TPU job {args.kernel}: scheduler status {status}.'
            if kind == 'terminal':
                message += ' Application results require separate verification.'
            sender = Path(__file__).with_name('telegram_send_message.py')
            sent = subprocess.run([sys.executable, str(sender), message], timeout=45)
            state['delivery'] = 'sent' if sent.returncode == 0 else f'failed or unknown (exit {sent.returncode}); not retried'
            save(args.state, state)
            if sent.returncode:
                raise RuntimeError(state['delivery'])
        else:
            state['last_status'] = status
            save(args.state, state)

if __name__ == '__main__':
    main()
