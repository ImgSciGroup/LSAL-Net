import csv
import json
import os
import time

import torch


# ============================================================
# 1. Time measurement
# ============================================================

def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def start_clock(device):
    synchronize(device)
    return time.perf_counter()


def end_clock(start, device):
    synchronize(device)
    return time.perf_counter() - start


# ============================================================
# 2. Parameters
# ============================================================

def params_of(*models):
    seen = set()
    count = 0

    for model in models:
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                count += p.numel()

    return count


# ============================================================
# 3. FLOPs
# ============================================================

def forward_flops(model, inputs):
    from torch.profiler import profile, ProfilerActivity

    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)

    first = next(
        v for v in inputs if isinstance(v, torch.Tensor)
    )

    activities = [ProfilerActivity.CPU]

    if first.device.type == 'cuda':
        activities.append(ProfilerActivity.CUDA)

    was_training = model.training

    try:
        model.eval()
        synchronize(first.device)

        with torch.inference_mode():
            with profile(
                    activities=activities,
                    with_flops=True
            ) as prof:
                model(*inputs)
                synchronize(first.device)

        result = sum(
            int(event.flops or 0)
            for event in prof.key_averages()
        )

        if result <= 0:
            return None, (
                'PyTorch profiler reported no FLOPs for this model.'
            )

        return result, None

    except Exception as exc:
        return None, '{}: {}'.format(
            type(exc).__name__, exc
        )

    finally:
        model.train(was_training)


def profile_prediction_dataset(model, dataset, device, batch_size=256):
    from torch.utils.data import DataLoader

    n = len(dataset)

    result = {
        'samples': n,
        'batch_size': batch_size,
        'full_batches': n // batch_size,
        'remainder': n % batch_size,
        'profiler_covered_flops': None,
        'note': 'forward-only profiler-covered FLOPs'
    }

    if n == 0:
        result['profiler_covered_flops'] = 0
        return result

    was_training = model.training
    model.eval()

    try:
        full_batches, remainder = divmod(n, batch_size)
        total = 0

        for size, count, start in (
                (batch_size, full_batches, 0),
                (remainder, int(remainder > 0),
                 full_batches * batch_size)
        ):
            if count == 0:
                continue

            subset = torch.utils.data.Subset(
                dataset,
                range(start, start + size)
            )

            batch = next(iter(DataLoader(
                subset,
                batch_size=size,
                shuffle=False,
                num_workers=0
            )))

            inputs = tuple(
                x.to(device)
                for x in batch[:4]
            )

            flops, issue = forward_flops(model, inputs)

            if issue:
                result['note'] += '; ERROR: ' + issue
                return result

            total += flops * count

        result['profiler_covered_flops'] = total
        result['gflops_total'] = total / 1e9
        result['gflops_per_sample'] = total / n / 1e9

        return result

    finally:
        model.train(was_training)


def _format_float(value):
    if value is None:
        return None
    return round(float(value), 6)


class ComplexityRecorder:

    def __init__(
            self,
            root,
            dataset_name,
            device,
            bands,
            num_superpixels=None
    ):

        self.root = root
        os.makedirs(root, exist_ok=True)

        self.info = {
            'dataset': str(dataset_name),
            'device': str(device),
            'torch': torch.__version__,
            'bands': int(bands),

            'num_superpixels': (
                int(num_superpixels)
                if num_superpixels is not None
                else None
            ),

            'params': {},
            'flops_one_forward': {},
            'flops_notes': {},
            'time_seconds': {},

            'definitions': {
                'params': (
                    'All three modules, unique trainable and '
                    'nontrainable nn.Parameters; '
                    'units M = 1e6 parameters.'
                ),

                'flops': (
                    'PyTorch profiler with_flops forward-only '
                    'per ONE input. Major matmul/convolution '
                    'operations; unsupported operators excluded. '
                    'F=2 per multiply-accumulate.'
                ),

                'Tr': (
                    'Graph pretraining + main detection-network '
                    'training + final_train; excludes preprocessing, '
                    'metrics/plot save, profiler.'
                ),

                'Te': (
                    'Sum of three original test_2 prediction loops '
                    '(trainl, trainu, test) to assemble full prediction; '
                    'excludes dataset construction, plotting and metrics.'
                ),
            },
        }

    def record_params(self, graph, guide, main=None):

        modules = {
            'LASWL_graph': graph,
            'Conv_guide': guide
        }

        if main is not None:
            modules['MainModule'] = main

        for name, module in modules.items():
            self.info['params'][name] = params_of(module)

        if main is not None:
            self.info['params']['LSAL_Net_total'] = params_of(
                graph, guide, main
            )

        self.save()

    def record_forward(
            self,
            name,
            model,
            inputs,
            batch=1
    ):

        value, issue = forward_flops(model, inputs)

        self.info['flops_one_forward'][name] = (
            _format_float(value / batch)
            if value is not None
            else None
        )

        if issue:
            self.info['flops_notes'][name] = issue

            print(
                '[complexity] {} FLOPs unavailable: {}'.format(
                    name, issue
                )
            )

        else:
            print(
                '[complexity] {}: {:.6f} G FLOPs / sample '
                '(profiled operators)'.format(
                    name, value / batch / 1e9
                )
            )

        self.save()

    def record_prediction_flops(self, name, result):
        self.info.setdefault(
            'prediction_flops', {}
        )[name] = result

        self.save()

    def record_time(self, name, seconds):

        self.info['time_seconds'][name] = _format_float(
            seconds
        )

        self.save()

    def save(self):

        dataset = (
            self.info['dataset']
            .replace('/', '_')
            .replace('\\', '_')
            .replace(' ', '_')
        )

        stem = 'LSAL_Net_{}'.format(dataset)

        # ========== JSON ==========

        jpath = os.path.join(
            self.root,
            stem + '_complexity.json'
        )

        with open(jpath, 'w', encoding='utf-8') as f:
            json.dump(
                self.info,
                f,
                indent=2,
                ensure_ascii=False
            )

        params = self.info['params']
        flops = self.info['flops_one_forward']
        times = self.info['time_seconds']

        train_parts = [
            'graph_train',
            'MainModule_train',
            'final_train'
        ]

        if all(k in times for k in train_parts):
            tr = sum(times[k] for k in train_parts)
        else:
            tr = None

        te = times.get('total_prediction')

        # ========== TXT ==========

        txtpath = os.path.join(
            self.root,
            stem + '_complexity.txt'
        )

        with open(txtpath, 'w', encoding='utf-8') as f:

            f.write(
                'Dataset: {} | device: {} | torch: {}\n'.format(
                    self.info['dataset'],
                    self.info['device'],
                    self.info['torch']
                )
            )

            f.write(
                'Params (M): {}\n'.format(
                    'pending'
                    if 'LSAL_Net_total' not in params
                    else '{:.6f}'.format(
                        params['LSAL_Net_total'] / 1e6
                    )
                )
            )

            for name, n in params.items():
                f.write(
                    '  {} params (M): {:.6f}\n'.format(
                        name, n / 1e6
                    )
                )

            f.write(
                'FLOPs: forward only, profiler-covered '
                'operations, NOT full pipeline total.\n'
            )

            for name, n in flops.items():
                value = (
                    'unavailable'
                    if n is None
                    else '{:.6f}'.format(n / 1e9)
                )

                f.write(
                    '  {} FLOPs (G/sample): {}\n'.format(
                        name, value
                    )
                )
            f.write(
                'Prediction loops (profiler-covered FLOPs only):\n'
            )

            pred = self.info.get('prediction_flops', {})

            for name, result in pred.items():
                f.write(
                    '  {}: {}\n'.format(name, result)
                )

            if pred and all(
                    x.get('profiler_covered_flops') is not None
                    for x in pred.values()
            ):
                total = sum(
                    x['profiler_covered_flops']
                    for x in pred.values()
                )

                f.write(
                    '  MainModule prediction FLOPs total (G): '
                    '{:.6f}\n'.format(total / 1e9)
                )

                count = sum(
                    x['samples'] for x in pred.values()
                )

                if count > 0:
                    f.write(
                        '  MainModule prediction FLOPs/sample (G): '
                        '{:.6f}\n'.format(total / count / 1e9)
                    )

            f.write(
                '  WARNING: Full LSAL-Net pipeline FLOPs '
                'are NOT available.\n'
            )

            for name, note in self.info['flops_notes'].items():
                f.write(
                    '  {} issue: {}\n'.format(
                        name, note
                    )
                )

            for name, seconds in times.items():
                f.write(
                    '  {} (s): {:.6f}\n'.format(
                        name, seconds
                    )
                )

            f.write(
                'Tr(s): {}\n'.format(
                    'pending'
                    if tr is None
                    else '{:.4f}'.format(tr)
                )
            )

            f.write(
                'Te(s): {}\n'.format(
                    'pending'
                    if te is None
                    else '{:.4f}'.format(te)
                )
            )

            f.write(
                'NOTE: Actual source loads pretrained w1/w2 '
                'from external MAT files; FLOPs for generating '
                'these weights are not the same as main network '
                'inference FLOPs.\n'
            )

        # ========== CSV ==========

        csvpath = os.path.join(
            self.root,
            stem + '_complexity.csv'
        )

        with open(
                csvpath,
                'w',
                newline='',
                encoding='utf-8-sig'
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                'Dataset',
                'Params(M)',
                'MainModule_FLOPs(G/sample)',
                'Graph_FLOPs(G/superpixel)',
                'ConvGuide_FLOPs(G/sample)',
                'Tr(s)',
                'Te(s)',
                'FLOPs_definition'
            ])

            writer.writerow([
                self.info['dataset'],

                (
                    ''
                    if 'LSAL_Net_total' not in params
                    else round(
                        params['LSAL_Net_total'] / 1e6, 6
                    )
                ),

                (
                    ''
                    if flops.get('MainModule') is None
                    else round(
                        flops['MainModule'] / 1e9, 6
                    )
                ),

                (
                    ''
                    if flops.get('LASWL_graph') is None
                    else round(
                        flops['LASWL_graph'] / 1e9, 6
                    )
                ),

                (
                    ''
                    if flops.get('Conv_guide') is None
                    else round(
                        flops['Conv_guide'] / 1e9, 6
                    )
                ),

                (
                    ''
                    if tr is None
                    else round(tr, 4)
                ),

                (
                    ''
                    if te is None
                    else round(te, 4)
                ),

                'partial forward profiler estimates; '
                'no complete-pipeline value'
            ])
