import json
import os
from collections import Counter

import torch


def _n_params(model):
    return sum(x.numel() for x in model.parameters())


def _thop(model, inputs, custom_ops=None):
    from thop import profile
    prior = model.training
    model.eval()
    try:
        with torch.no_grad():
            macs, pars = profile(model, inputs=inputs, custom_ops=custom_ops or {}, verbose=False)
    finally:
        model.train(prior)
    return float(macs), float(pars)


def _graph_conv_count(module, inputs, output):
    """Count both torch.mm calls of the custom GraphConvolution.

    x[n, d_in] @ weight[d_in, d_out] and adj[n, n] @ support[n, d_out].
    """
    x, adj = inputs
    n, d_in = x.shape
    d_out = module.weight.shape[1]
    ops = n * d_in * d_out + adj.shape[0] * adj.shape[1] * d_out
    module.total_ops += torch.as_tensor([ops], device=module.total_ops.device, dtype=module.total_ops.dtype)


def _attention_count(module, inputs, output):
    """Additional qk^T and attention*v matmul MACs (Linear handled by THOP)."""
    x = inputs[0]
    batch, tokens, _ = x.shape
    # Both attention matmuls use [B, H, N, d_head].
    qk_and_av = 2 * batch * module.heads * tokens * tokens * (module.to_qkv.out_features // (3 * module.heads))
    module.total_ops += torch.as_tensor([qk_and_av], device=module.total_ops.device, dtype=module.total_ops.dtype)


def produce_four_metrics(
    *, main_model, graph_model, conv_model, main_inputs,
    edge_t1, edge_t2, affin_t1, affin_t2,
    num_pixels, num_predictions, recorder, dataset_id,
    out_dir='parameter'
):

    import GModel
    try:
        import thop  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('Please install THOP first: pip install thop') from exc

    custom_ops = {
        GModel.GraphConvolution: _graph_conv_count,
        GModel.Attention: _attention_count,
    }
    main_inputs = tuple(v.detach()[:1] for v in main_inputs)
    main_macs, main_thop_params = _thop(main_model, main_inputs, custom_ops)

    # Graph forward input shape: [BANDS, 3], adjacency [BANDS, BANDS],
    # guide vectors [BANDS]. THOP may not cover every custom op.
    groups = Counter()
    for j in range(len(edge_t1)):
        groups[(tuple(edge_t1[j].shape), tuple(edge_t2[j].shape),
                tuple(affin_t1[j][1].shape), tuple(affin_t2[j][1].shape))] += 1

    device = main_inputs[0].device
    graph_macs = 0.0
    graph_cases = []
    graph_errors = []
    for dims, repeat in groups.items():
        j = next(j for j in range(len(edge_t1))
                 if (tuple(edge_t1[j].shape), tuple(edge_t2[j].shape),
                     tuple(affin_t1[j][1].shape), tuple(affin_t2[j][1].shape)) == dims)
        n1 = torch.as_tensor(edge_t1[j], dtype=torch.float32, device=device)
        n2 = torch.as_tensor(edge_t2[j], dtype=torch.float32, device=device)
        a1 = torch.as_tensor(affin_t1[j][1], dtype=torch.float32, device=device)
        a2 = torch.as_tensor(affin_t2[j][1], dtype=torch.float32, device=device)
        # Actual feature guides are input-dependent, but FLOPs do not depend on
        # guide *values*. The graph forward's guide shapes must match each node.
        g1 = torch.zeros(n1.shape[0], device=device)
        g2 = torch.zeros(n1.shape[0], device=device)
        g3 = torch.zeros(n1.shape[0], device=device)
        try:
            one, _ = _thop(graph_model, (n1, n2, a1, a2, g1, g2, g3), custom_ops)
            graph_macs += one * repeat
            graph_cases.append({'shapes': str(dims), 'count': repeat,
                                'macs_per_graph': one})
        except Exception as exc:
            graph_errors.append({'shapes': str(dims), 'count': repeat,
                                 'issue': str(exc)})

    total_params = _n_params(main_model) + _n_params(graph_model) + _n_params(conv_model)
    executed_neural_params = _n_params(main_model) + _n_params(graph_model)
    train_seconds = sum(recorder.info['time_seconds'].get(x, 0.0) for x in (
        'graph_train', 'MainModule_train', 'final_train'))
    test_seconds = recorder.info['time_seconds'].get('total_prediction')
    time_complete = all(x in recorder.info['time_seconds'] for x in (
        'graph_train', 'MainModule_train', 'final_train', 'total_prediction'))

    graph_macs_per_prediction = (graph_macs / num_predictions) if num_predictions else None
    covered_macs_per_prediction = (main_macs + graph_macs_per_prediction
                                   if graph_macs_per_prediction is not None and not graph_errors else None)

    result = {
        'dataset': dataset_id,
        'input_shape_per_tensor': list(main_inputs[0].shape),
        'num_predictions': int(num_predictions),
        'num_pixels': int(num_pixels),
        'superpixels': len(edge_t1),
        'params_M_all_three_instantiated': total_params / 1e6,
        'params_M_in_current_active_forward': executed_neural_params / 1e6,
        'params_M_main': _n_params(main_model) / 1e6,
        'params_M_graph': _n_params(graph_model) / 1e6,
        'params_M_conv_guide': _n_params(conv_model) / 1e6,
        'thop_params_M_main_reported': main_thop_params / 1e6,
        'thop_main_MACs_G_per_prediction': main_macs / 1e9,
        'thop_all_graphs_MACs_G_per_image': graph_macs / 1e9 if not graph_errors else None,
        'thop_graph_amortized_MACs_G_per_prediction': (
            graph_macs_per_prediction / 1e9 if graph_macs_per_prediction is not None and not graph_errors else None),
        'thop_neural_forward_MACs_G_per_prediction': (
            covered_macs_per_prediction / 1e9 if covered_macs_per_prediction is not None else None),
        'convention_2xMACs_GFLOPs_per_prediction': (
            2 * covered_macs_per_prediction / 1e9 if covered_macs_per_prediction is not None else None),
        'Tr_seconds': train_seconds if time_complete else None,
        'Te_seconds': test_seconds if time_complete else None,
        'graph_cases': graph_cases,
        'graph_errors': graph_errors,
        'limitations': [
            'THOP counts supported neural-network MACs, not all arithmetic FLOPs.',
            'Graph counts are exact for identical tensor shapes and static graph paths; actual superpixel forward calls were not replayed for each superpixel.',
            'Graph features use shape-correct guide tensors; the computation count is value-independent for this graph model.',
            'SLIC segmentation, NumPy adjacency construction, spectral-weight map projection, patch generation, and MAT I/O are excluded.',
            'The actual get_all_feature() path does not call Conv_guide; its params are counted in three-module Params but its MACs are excluded from active inference.',
            'MainModule THOP counts can omit unsupported ops. Reconcile custom attention and parameter coverage before treating as exhaustive.',
            'Tr and Te are copied from unprofiled stages; they exclude data preprocessing and the newly added THOP profiling time.',
        ],
    }
    os.makedirs(out_dir, exist_ok=True)
    name = f'LSAL_Net_dataset_{dataset_id}_FOUR_METRICS'
    json_path = os.path.join(out_dir, name + '.json')
    txt_path = os.path.join(out_dir, name + '.txt')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    def fmt(x, precision=6):
        return 'UNAVAILABLE' if x is None else f'{x:.{precision}f}'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('LSAL-Net four metrics | HsiNet THOP-style network-forward comparison\n')
        f.write(f'Dataset: {dataset_id} | main input: {result["input_shape_per_tensor"]}\n')
        f.write(f'Params (M, three instantiated modules): {fmt(result["params_M_all_three_instantiated"])}\n')
        f.write(f'Params (M, graph+main active forward): {fmt(result["params_M_in_current_active_forward"])}\n')
        f.write(f'MainModule THOP MACs (G/sample): {fmt(result["thop_main_MACs_G_per_prediction"])}\n')
        f.write(f'LASWL total THOP MACs (G/image): {fmt(result["thop_all_graphs_MACs_G_per_image"])}\n')
        f.write(f'LASWL amortized THOP MACs (G/sample): {fmt(result["thop_graph_amortized_MACs_G_per_prediction"])}\n')
        f.write(f'Covered neural-network MACs (G/sample): {fmt(result["thop_neural_forward_MACs_G_per_prediction"])}\n')
        f.write(f'2xMACs conversion GFLOPs (G/sample): {fmt(result["convention_2xMACs_GFLOPs_per_prediction"])}\n')
        f.write(f'Tr (s): {fmt(result["Tr_seconds"], 4)}\n')
        f.write(f'Te (s): {fmt(result["Te_seconds"], 4)}\n')
        if graph_errors:
            f.write('ERROR: Some superpixel shape groups failed; no full neural-network sum is reported.\n')
            for err in graph_errors: f.write('  ' + str(err) + '\n')
        f.write('\nScope / limitations:\n')
        for lim in result['limitations']:
            f.write(' - ' + lim + '\n')
    print('\n' + '=' * 64)
    print(open(txt_path, encoding='utf-8').read())
    print('Four metrics saved:', txt_path, json_path)
    return result
