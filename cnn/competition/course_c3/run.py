"""Run the final basic submission's 1168-parameter model on NutShellGPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / 'third_party/nutshellgpu'
sys.path.insert(0, str(UPSTREAM / 'toolchain'))
from ntcc import compile_file
from ntruntime import Session


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(path):
    data = path.read_bytes()
    if len(data) != 4748 or data[:8] != b'SCNNA001':
        raise ValueError('Expected final basic model SCNNA001, 4748 bytes')
    values = struct.unpack_from('<11I2fQQ', data, 8)
    if values[:11] != (1, 1, 28, 28, 10, 3, 5, 2, 2, 2, 1) or values[13] != 1168:
        raise ValueError('Model architecture differs from the final basic submission')
    mean, inv_std = values[11:13]
    checksum = 14695981039346656037
    for byte in data[52:60] + data[76:]:
        checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
    weights = np.frombuffer(data, dtype='<f4', offset=76).copy()
    if checksum != values[14] or not np.isfinite(weights).all() or not np.isfinite([mean, inv_std]).all() or inv_std <= 0:
        raise ValueError('Model checksum or numeric metadata invalid')
    return weights, mean, inv_std


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['func', 'cycle'], required=True)
    p.add_argument('--model', type=Path, default=HERE/'assets/model.bin')
    p.add_argument('--data', type=Path, default=ROOT/'data_mnist')
    p.add_argument('--reference', type=Path, required=True, help='Logits from reference.cpp using the original basic source')
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--exe', type=Path, default=UPSTREAM/'build/toolchain/ntsim')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--variant', choices=['baseline','normalize','tile','tile_normalized','transpose','native_dense','fused','combined','tile_native'], default='baseline')
    args = p.parse_args()
    if args.limit < 1 or args.offset < 0 or args.offset + args.limit > 10000:
        p.error('Sample range must lie within 0..9999')
    args.out.mkdir(parents=True, exist_ok=False)
    weights, mean, inv_std = load_model(args.model)
    image_path = args.data/'t10k-images-idx3-ubyte'
    label_path = args.data/'t10k-labels-idx1-ubyte'
    raw = image_path.read_bytes()
    labels_raw = label_path.read_bytes()
    if len(raw) != 7840016 or struct.unpack('>4I', raw[:16]) != (2051, 10000, 28, 28):
        raise ValueError('Invalid official MNIST images')
    if len(labels_raw) != 10008 or struct.unpack('>2I', labels_raw[:8]) != (2049, 10000):
        raise ValueError('Invalid official MNIST labels')
    labels = np.frombuffer(labels_raw, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError('Invalid labels')
    reference = np.fromfile(args.reference, dtype='<f4')
    if reference.size != 100000 or not np.isfinite(reference).all():
        raise ValueError('Invalid independent reference logits')
    reference = reference.reshape(10000, 10)
    compiled = args.out/'compiled'
    compiled.mkdir()
    modules = {name: compile_file(HERE/(name+'.ntcu'), compiled/name) for name in ['c3_features', 'c3_dense']}
    modules['argmax'] = compile_file(HERE.parent/'kernels/argmax.ntcu', compiled/'argmax')
    optimized = HERE/'optimization'
    for name in ['normalize','normalized_features','tile','tile_normalized','dense_transposed','dense_native','dense_fused']:
        modules[name] = compile_file(optimized/(name+'.ntcu'), compiled/name)
    for name in ['c3_features', 'c3_dense']:
        if 'FFMA ' in (compiled/(name+'.ntasm')).read_text():
            raise ValueError('Unexpected fused arithmetic: ' + name)
    source_hashes = {str(f.relative_to(ROOT)): sha(f) for f in [HERE/'run.py', HERE/'c3_features.ntcu', HERE/'c3_dense.ntcu', HERE.parent/'kernels/argmax.ntcu', *sorted(optimized.glob('*.ntcu'))]}
    outputs, predictions, records = [], [], []
    session = Session(modules['c3_features'], args.backend, executable=args.exe.resolve())
    started = time.perf_counter()
    last_cycles = 0
    try:
        ids = {name: session.load_module(path) for name, path in modules.items()}
        device_weights = session.upload(weights.tobytes())
        image_buffer = session.malloc(784*4)
        feature_buffer = session.malloc(108*4)
        logits_buffer = session.malloc(10*4)
        prediction_buffer = session.malloc(4)
        normalized_buffer = session.malloc(784*4)
        transposed = weights.copy()
        transposed[78:1158] = weights[78:1158].reshape(10,108).T.reshape(-1)
        transposed_weights = session.upload(transposed.tobytes())
        with (args.out/'layers.jsonl').open('w') as log:
            for index in range(args.offset, args.offset + args.limit):
                # Identical float32 input conversion to the basic submission.
                image = np.frombuffer(raw, dtype=np.uint8, count=784, offset=16+index*784).astype('<f4') / np.float32(255)
                session.write(image_buffer, image.tobytes())
                layers = []
                launches = [
                    ('features', 'c3_features', (4,), (32,), {'input': image_buffer, 'weight': device_weights, 'mean': mean, 'inv_std': inv_std, 'output': feature_buffer}),
                    ('dense', 'c3_dense', (1,), (10,), {'input': feature_buffer, 'weight': device_weights, 'output': logits_buffer}),
                    ('argmax', 'argmax', (1,), (1,), {'input': logits_buffer, 'count': 10, 'output': prediction_buffer}),
                ]
                variant = args.variant
                if variant in ('normalize','tile_normalized','combined'):
                    launches.insert(0, ('normalize','normalize',(25,),(32,), {'input':image_buffer,'output':normalized_buffer,'mean':mean,'inv_std':inv_std}))
                    launches[1][4]['input'] = normalized_buffer
                    item = list(launches[1]); item[1] = 'normalized_features' if variant == 'normalize' else 'tile_normalized'; launches[1] = tuple(item)
                    if variant != 'normalize':
                        item=list(launches[1]);item[2]=(1,);item[3]=(108,);launches[1]=tuple(item)
                elif variant in ('tile','tile_native'):
                    item = list(launches[0]); item[1] = 'tile';item[2]=(1,);item[3]=(108,); launches[0] = tuple(item)
                dense_index = -2
                if variant == 'transpose':
                    item = list(launches[dense_index]); item[1] = 'dense_transposed'; item[4]['weight'] = transposed_weights; launches[dense_index] = tuple(item)
                elif variant in ('native_dense','combined','tile_native'):
                    item = list(launches[dense_index]); item[1] = 'dense_native'; launches[dense_index] = tuple(item)
                elif variant == 'fused':
                    item = list(launches[dense_index]); item[1] = 'dense_fused'; item[4]['prediction'] = prediction_buffer; launches[dense_index] = tuple(item); launches.pop()
                for layer, name, grid, block, arguments in launches:
                    session.launch(grid, block, arguments, module=ids[name], dynamic_smem=40 if name == 'dense_fused' else 0)
                    event = session.synchronize(100000000)
                    record = {'layer': layer, 'execution': event}
                    if args.backend == 'cycle':
                        record['cycles'] = event['cycles'] - last_cycles
                        if record['cycles'] < 0:
                            raise ValueError('Nonmonotonic simulator cycles')
                        last_cycles = event['cycles']
                    layers.append(record)
                actual = np.frombuffer(session.download(logits_buffer, 40), dtype='<f4').copy()
                prediction = struct.unpack('<i', session.download(prediction_buffer, 4))[0]
                np.testing.assert_allclose(actual, reference[index], atol=2e-4, rtol=2e-4)
                if prediction != int(reference[index].argmax()) or prediction != int(actual.argmax()):
                    raise ValueError('Prediction mismatch at image ' + str(index))
                outputs.append(actual)
                predictions.append(prediction)
                row = {'sample': index, 'prediction': prediction, 'layers': layers}
                log.write(json.dumps(row)+'\n')
                records.append(row)
                if (index-args.offset+1) % 250 == 0:
                    log.flush()
                    print('VERIFIED', index-args.offset+1, '/', args.limit, flush=True)
    finally:
        session.close()
    actual = np.asarray(outputs, dtype='<f4')
    actual.tofile(args.out/'logits.bin')
    ref = reference[args.offset:args.offset+args.limit]
    result = {'backend': args.backend, 'variant':args.variant,'architecture': 'final-basic-c3-stride2-v1', 'parameters': 1168,
              'count': args.limit, 'offset': args.offset, 'accuracy': float(np.mean(np.asarray(predictions) == labels[args.offset:args.offset+args.limit])),
              'prediction_agreement': 1.0, 'max_absolute_error': float(np.max(np.abs(actual-ref))),
              'bitwise_logits_equal_reference': bool(np.array_equal(actual.view(np.uint32), ref.view(np.uint32))),
              'model_sha256': sha(args.model), 'images_sha256': sha(image_path), 'labels_sha256': sha(label_path),
              'reference_sha256': sha(args.reference), 'source_sha256': source_hashes, 'ntsim_sha256': sha(args.exe),
              'normalization': '(float32(uint8)/255 - model.mean) * model.inv_std', 'fused_multiply_add': False,
              'host_verification_seconds': time.perf_counter()-started, 'platform': platform.platform(), 'python': platform.python_version(), 'numpy': np.__version__,
              'timing_note': 'host verification includes protocol and correctness; simulated cycles exclude host work; not official competition score'}
    if args.backend == 'cycle':
        result['total_cycles'] = sum(v['cycles'] for r in records for v in r['layers'])
        result['simulated_ms_at_1ghz'] = result['total_cycles']/1e6
    (args.out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
