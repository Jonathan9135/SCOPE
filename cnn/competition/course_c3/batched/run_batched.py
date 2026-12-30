"""Run the batched c3 kernel (16 images per launch) on NutShellGPU."""
import time
STARTED = time.perf_counter()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import platform  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
COURSE = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/'third_party/nutshellgpu/toolchain'))
import kernel  # noqa: E402
import ntmodule  # noqa: E402
from ntruntime import Session  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(path):
    data = Path(path).read_bytes()
    if len(data) != 4748 or data[:8] != b'SCNNA001':
        raise ValueError('Expected final basic model SCNNA001, 4748 bytes')
    values = struct.unpack_from('<11I2fQQ', data, 8)
    if values[:11] != (1, 1, 28, 28, 10, 3, 5, 2, 2, 2, 1) or values[13] != 1168:
        raise ValueError('Model architecture differs from the final basic submission')
    checksum = 14695981039346656037
    for byte in data[52:60] + data[76:]:
        checksum = ((checksum ^ byte)*1099511628211) & ((1 << 64) - 1)
    weights = np.frombuffer(data, dtype='<f4', offset=76).copy()
    mean, inv_std = np.float32(values[11]), np.float32(values[12])
    if checksum != values[14] or not np.isfinite(weights).all() or not np.isfinite([mean, inv_std]).all() or inv_std <= 0:
        raise ValueError('Model checksum or numeric metadata invalid')
    return weights, mean, inv_std


def load_mnist(data_dir):
    image_path, label_path = Path(data_dir)/'t10k-images-idx3-ubyte', Path(data_dir)/'t10k-labels-idx1-ubyte'
    raw, labels_raw = image_path.read_bytes(), label_path.read_bytes()
    if len(raw) != 7840016 or struct.unpack('>4I', raw[:16]) != (2051, 10000, 28, 28):
        raise ValueError('Invalid official MNIST images')
    if len(labels_raw) != 10008 or struct.unpack('>2I', labels_raw[:8]) != (2049, 10000):
        raise ValueError('Invalid official MNIST labels')
    images = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(10000, 784)
    labels = np.frombuffer(labels_raw, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError('Invalid labels')
    return images, labels, image_path, label_path


def build_module(out_dir, mean, inv_std, emit_logits, B=kernel.B_DEFAULT):
    asm, threads, smem = kernel.generate(mean, inv_std, B=B, emit_logits=emit_logits)
    name = 'c3_batched_logits' if emit_logits else 'c3_batched'
    return ntmodule.build(asm, kernel.PARAMS, out_dir, name), threads, smem


class Device:
    """Persistent device buffers; the region buffer is rewritten for every batch."""

    def __init__(self, session, weights, threads, smem, B=kernel.B_DEFAULT):
        self.s, self.B, self.threads, self.smem = session, B, threads, smem
        base = session.malloc(B*784 + kernel.CW_BYTES + kernel.DW_BYTES + 128 + B*40 + 512)
        align = lambda x: (x + 127)//128*128  # noqa: E731
        self.region = align(base)
        self.dense = align(self.region + B*784 + kernel.CW_BYTES)
        self.pred = align(self.dense + kernel.DW_BYTES)
        self.logits = self.pred + 128
        conv = np.zeros(kernel.CW_BYTES//4, dtype='<f4')
        conv[:78] = weights[:78]
        dense = np.zeros(kernel.DW_BYTES//4, dtype='<f4')
        dense[:1090] = weights[78:1168]
        session.write(self.region + B*784, conv.tobytes())
        session.write(self.dense, dense.tobytes())

    def infer(self, images, logits=False):
        n = len(images)
        if not 1 <= n <= self.B:
            raise ValueError('batch size must be 1..B')
        batch = np.zeros((self.B, 784), dtype=np.uint8)
        batch[:n] = images
        self.s.write(self.region, batch.tobytes())
        if not hasattr(self,'t0'): self.t0=time.perf_counter()
        self.s.launch((1,), (self.threads,), {'region': self.region, 'dense': self.dense,
                                              'pred': self.pred, 'logits': self.logits}, dynamic_smem=self.smem)
        event = self.s.synchronize(100000000)
        self.t1=time.perf_counter()
        predictions = np.frombuffer(self.s.download(self.pred, n), dtype=np.uint8).astype(np.int64)
        values = np.frombuffer(self.s.download(self.logits, n*40), dtype='<f4').reshape(n, 10).copy() if logits else None
        return predictions, values, event


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['func', 'cycle'], required=True)
    p.add_argument('--model', type=Path, default=COURSE/'assets/model.bin')
    p.add_argument('--data', type=Path, default=ROOT/'data_mnist')
    p.add_argument('--reference', type=Path, required=True, help='logits from reference.cpp (original basic source)')
    p.add_argument('--limit', type=int, default=10000)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--exe', type=Path, default=ROOT/'third_party/nutshellgpu/build/toolchain/ntsim')
    p.add_argument('--verify-logits', action='store_true', help='also store logits and require bitwise equality')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.limit < 1 or args.offset < 0 or args.offset + args.limit > 10000:
        p.error('Sample range must lie within 0..9999')
    args.out.mkdir(parents=True, exist_ok=False)
    weights, mean, inv_std = load_model(args.model)
    images, labels, image_path, label_path = load_mnist(args.data)
    reference = np.fromfile(args.reference, dtype='<f4')
    if reference.size != 100000 or not np.isfinite(reference).all():
        raise ValueError('Invalid independent reference logits')
    reference = reference.reshape(10000, 10)
    module, threads, smem = build_module(args.out/'module', mean, inv_std, args.verify_logits)
    meta = json.loads(module.read_text())
    B = kernel.B_DEFAULT
    selected = images[args.offset:args.offset + args.limit]
    predictions, logits, launch_cycles = [], [], []
    # Program time: simulator process start to exit, including model/data transfer.
    program_started = time.perf_counter()
    session = Session(module, args.backend, executable=args.exe.resolve())
    try:
        device = Device(session, weights, threads, smem)
        last = 0
        for start in range(0, args.limit, B):
            pred, values, event = device.infer(selected[start:start + B], logits=args.verify_logits)
            predictions.append(pred)
            if values is not None:
                logits.append(values)
            if args.backend == 'cycle':
                if event['cycles'] < last:
                    raise ValueError('Nonmonotonic simulator cycles')
                launch_cycles.append(event['cycles'] - last)
                last = event['cycles']
    finally:
        session.close()
    program_seconds = time.perf_counter() - program_started
    predictions = np.concatenate(predictions)
    ref = reference[args.offset:args.offset + args.limit]
    expected = ref.argmax(1)
    np.savetxt(args.out/'predictions.txt', predictions, fmt='%d')
    result = {'backend': args.backend, 'kernel': 'c3-batched-u8lut-b16', 'architecture': 'final-basic-c3-stride2-v1',
              'parameters': 1168, 'count': args.limit, 'offset': args.offset, 'batch': B, 'launches': len(range(0, args.limit, B)),
              'threads_per_launch': threads, 'registers': meta['registers'], 'dynamic_shared_bytes': smem,
              'kernel_instructions': meta['instructions'], 'emit_logits': args.verify_logits,
              'accuracy': float(np.mean(predictions == labels[args.offset:args.offset + args.limit])),
              'prediction_agreement': float(np.mean(predictions == expected)),
              'model_sha256': sha(args.model), 'images_sha256': sha(image_path), 'labels_sha256': sha(label_path),
              'reference_sha256': sha(args.reference), 'ntsim_sha256': sha(args.exe), 'kernel_code_sha256': meta['code_sha256'],
              'source_sha256': {str(f.relative_to(ROOT)): sha(f) for f in sorted(HERE.glob('*.py'))},
              'normalization': 'LUT[u8] = (fl(u8/255) - model.mean) * model.inv_std, built on the GPU', 'fused_multiply_add_in_network': False,
              'program_seconds': program_seconds, 'platform': platform.platform(), 'python': platform.python_version(), 'numpy': np.__version__,
              'timing_note': 'program_seconds: simulator process lifetime incl. transfers; simulated cycles exclude host work'}
    if args.verify_logits:
        logits = np.concatenate(logits)
        logits.astype('<f4').tofile(args.out/'logits.bin')
        result['bitwise_logits_equal_reference'] = bool(np.array_equal(logits.view(np.uint32), ref.view(np.uint32)))
        result['max_absolute_error'] = float(np.max(np.abs(logits - ref)))
    if launch_cycles:
        (args.out/'launch-cycles.json').write_text(json.dumps(launch_cycles) + '\n')
        result['total_cycles'] = int(sum(launch_cycles))
        result['simulated_ms_at_1ghz'] = result['total_cycles']/1e6
        result['first_launch_cycles'] = int(launch_cycles[0])
        result['steady_launch_cycles_median'] = int(np.median(launch_cycles[1:])) if len(launch_cycles) > 1 else int(launch_cycles[0])
    result['infer_seconds']=device.t1-device.t0
    result['process_seconds'] = time.perf_counter() - STARTED
    (args.out/'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    if result['prediction_agreement'] != 1.0:
        raise SystemExit('Prediction mismatch against the independent reference')
    if args.verify_logits and not result['bitwise_logits_equal_reference']:
        raise SystemExit('Logits differ from the independent reference')


if __name__ == '__main__':
    main()
