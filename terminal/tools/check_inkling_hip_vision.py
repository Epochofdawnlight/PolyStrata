"""Manual acceptance only. Running this script loads an image encoder or sends inference requests."""
import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import urllib.request


def sve(path):
    import numpy as np
    with path.open('rb') as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError(f'{path}: truncated SVE header')
        magic, count, nx, ny, width = struct.unpack('<5i', header)
        if magic != 0x31455653 or min(count, nx, ny, width) <= 0 or count != nx * ny:
            raise ValueError(f'{path}: invalid SVE geometry')
        values = np.frombuffer(stream.read(), dtype='<f4').copy()
    if values.size != count * width or not np.isfinite(values).all():
        raise ValueError(f'{path}: invalid length or NaN/Inf embeddings')
    return values.reshape(count, width)


def embeddings(args, cfg):
    import numpy as np
    vision = cfg['vision']
    env = dict(os.environ)
    env.update(cfg.get('env', {}))
    env['PATH'] = os.pathsep.join(cfg.get('lib_dirs', [])) + os.pathsep + env.get('PATH', '')
    # Match the language server's selected HIP ordinal, including systems with an iGPU.
    env['HIP_VISIBLE_DEVICES'] = str(cfg.get('hip_ordinal', cfg.get('gpu', 0)))
    suffix = '.exe' if os.name == 'nt' else ''
    readers = {'cpu': vision['cpu_exe'], 'hip': vision.get('gpu_exe') or
               str(Path(vision['exe']).with_name('strata-vision-hip' + suffix))}
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    reports = []
    with tempfile.TemporaryDirectory(prefix='inkling-vision-') as temporary:
        work = Path(temporary)
        for i, image in enumerate(args.image):
            shutil.copyfile(image, work / f'image{i}.img')
        for kind, executable in readers.items():
            command = [executable, '--mmproj', vision['mmproj'], '--max-tokens', str(vision.get('max_tokens', 4096))]
            if kind == 'hip':
                command.append('--gpu')
            protocol = ''.join(f'ENC image{i}.img {kind}{i}.sve\n' for i in range(len(args.image))) + 'QUIT\n'
            with (destination / f'{kind}-encoder.log').open('wb') as log:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=log, text=True, encoding='utf-8', cwd=work, env=env)
                try:
                    output, _ = process.communicate(protocol, timeout=args.timeout)
                except BaseException:
                    process.kill(); process.communicate()
                    raise
            if process.returncode or not output.startswith('READY ') or sum(x.startswith('OK ') for x in output.splitlines()) != len(args.image):
                raise RuntimeError(f'{kind} image encoder failed; see {destination / (kind + "-encoder.log")}')
            for i in range(len(args.image)):
                shutil.copyfile(work / f'{kind}{i}.sve', destination / f'{kind}{i}.sve')
    accepted = True
    for i in range(len(args.image)):
        cpu, hip = sve(destination / f'cpu{i}.sve'), sve(destination / f'hip{i}.sve')
        if cpu.shape != hip.shape:
            raise ValueError('CPU and HIP embedding shapes differ')
        a, b = cpu.astype(np.float64), hip.astype(np.float64)
        cosine = float(np.vdot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))
        relative = float(np.linalg.norm(a - b) / max(float(np.linalg.norm(a)), 1e-30))
        passed = cosine >= args.min_cosine and relative <= args.max_relative_error
        accepted = accepted and passed
        reports.append({'image': i, 'shape': list(cpu.shape), 'finite': True, 'cosine': cosine,
                        'relative_l2_error': relative, 'max_abs_error': float(np.max(np.abs(a - b))), 'accepted': passed})
    print(json.dumps(reports, indent=2))
    return 0 if accepted else 1


def gateway(args, cfg):
    key = os.environ.get(args.key_env)
    if not key:
        raise ValueError(f'Set {args.key_env} to the existing Gateway API key')
    if len(args.image) < 2:
        raise ValueError('Supply two visibly different images with --image A --image B')
    trace = Path(args.engine_log) if args.engine_log else None
    start = trace.stat().st_size if trace and trace.exists() else 0
    def request(images, stream=False):
        content = [{'type': 'text', 'text': args.prompt}]
        for path in images:
            encoded = base64.b64encode(Path(path).read_bytes()).decode('ascii')
            mime = mimetypes.guess_type(str(path))[0] or 'image/png'
            content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + encoded}})
        body = {'model': cfg['model_name'], 'messages': [{'role': 'user', 'content': content}],
                'temperature': 0, 'reasoning_effort': 'none', 'max_tokens': args.max_tokens, 'stream': stream}
        req = urllib.request.Request(args.api_base.rstrip('/') + '/chat/completions',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        # Loopback Gateway traffic never goes through a system HTTP proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=args.timeout) as response:
            raw = response.read().decode('utf-8')
        if stream:
            if 'data: [DONE]' not in raw:
                raise ValueError('Streaming response did not finish')
            for line in raw.splitlines():
                if line.startswith('data: ') and line[6:] != '[DONE]':
                    json.loads(line[6:])
            return raw
        result = json.loads(raw)
        return result['choices'][0]['message'].get('content') or ''
    first, second = request(args.image[:1]), request(args.image[1:2])
    request(args.image[:2], stream=True)
    injected = None
    if trace:
        with trace.open('rb') as handle:
            handle.seek(start)
            injected = b'strata-poly vision: injected image_spans=' in handle.read()
        if not injected:
            raise ValueError('No new native image injection trace; use STRATA_INKLING_VISION_TRACE=1')
    changed = first != second
    print(json.dumps({'first': first, 'second': second, 'outputs_differ': changed,
                      'multi_image_stream_finished': True, 'native_injection_observed': injected}, ensure_ascii=False, indent=2))
    return 0 if changed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['embeddings', 'gateway'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--image', action='append', required=True)
    parser.add_argument('--output', default='vision-acceptance')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--min-cosine', type=float, default=0.99)
    parser.add_argument('--max-relative-error', type=float, default=0.05)
    parser.add_argument('--api-base', default='http://127.0.0.1:8080/v1')
    parser.add_argument('--key-env', default='STRATA_API_KEY')
    parser.add_argument('--engine-log')
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--prompt', default='Describe the distinctive objects, colors and any readable text in the supplied image(s).')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    return embeddings(args, cfg) if args.mode == 'embeddings' else gateway(args, cfg)


if __name__ == '__main__':
    raise SystemExit(main())
