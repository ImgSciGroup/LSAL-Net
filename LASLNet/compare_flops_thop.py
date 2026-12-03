import argparse
from pathlib import Path
import torch
from GModel import MainModule, Conv_Guide_Network, Local_Spectral_feature_extraction


def profile_main(model, inputs, out_path=None):
    try:
        from thop import profile
    except ImportError as exc:
        raise RuntimeError('THOP not installed. Run: pip install thop') from exc

    original_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            macs, thop_params = profile(model, inputs=tuple(inputs), verbose=False)
    finally:
        model.train(original_training)

    p_main = sum(p.numel() for p in model.parameters())
    lines = [
        'Tool: THOP (same profile(model, inputs=...) API as HsiNet)',
        'Scope: MainModule.forward with four input tensors',
        'Batch size: {}'.format(inputs[0].shape[0]),
        'Input shape each: {}'.format(tuple(inputs[0].shape)),
        'THOP MACs/batch (G): {:.9f}'.format(macs / 1e9),
        'THOP MACs/sample (G): {:.9f}'.format(macs / 1e9 / inputs[0].shape[0]),
        'THOP params (M): {:.9f}'.format(thop_params / 1e6),
        'MainModule actual params (M): {:.9f}'.format(p_main / 1e6),
        'Convention-only 2*MACs GFLOPs/sample: {:.9f}'.format(2 * macs / 1e9 / inputs[0].shape[0]),
        'WARNING: THOP may omit unsupported functional/custom operations, including some attention ops.',
        'WARNING: This excludes LASWL weight generation, graph construction, MAT preprocessing and Conv_guide.',
        'WARNING: Do not equate THOP MACs with PyTorch profiler FLOPs.',
    ]
    report = '\n'.join(lines) + '\n'
    print(report)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(report, encoding='utf-8')
        print('Saved:', dest)
    return macs, thop_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bands', type=int, default=154)
    ap.add_argument('--patch', type=int, default=9)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--output', default='parameter/LSAL_MainModule_THOP.txt')
    args = ap.parse_args()
    if args.patch != 9:
        ap.error('MainModule has a fixed 9x9 flatten/FC dimension. Use --patch 9.')
    device = torch.device(args.device)
    model = MainModule(args.bands).to(device)
    input_tensors = tuple(torch.zeros(args.batch, args.bands, args.patch, args.patch, device=device) for _ in range(4))
    profile_main(model, input_tensors, args.output)
    extra_conv = sum(p.numel() for p in Conv_Guide_Network(args.bands).parameters())
    extra_graph = sum(p.numel() for p in Local_Spectral_feature_extraction(3).parameters())
    print('All 3 instantiated modules params (M): {:.9f}'.format((sum(p.numel() for p in model.parameters()) + extra_conv + extra_graph) / 1e6))


if __name__ == '__main__':
    main()
