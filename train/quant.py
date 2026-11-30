from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import argparse
import os
import numpy as np
import torch
from snn7_model import SNN7
from tqdm.auto import tqdm
from braincog.datasets import get_cifar10_data
from braincog.base.node.node import MultiLIFNode
from braincog.model_zoo.base_module import BaseConvModule
import quant_utils
import json

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def train(model, train_loader, optimizer, prune_optimizer, criterion, device):
    model.train()
    model.to(device)
    for inputs, targets in tqdm(train_loader, desc='train', leave=False):
        # Move the data from CPU to GPU
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Reset the gradients (from the last iteration)
        optimizer.zero_grad()
        prune_optimizer.zero_grad()

        # Forward inference
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Backward propagation
        loss.backward()

        # Update optimizer and LR scheduler
        optimizer.step()
        prune_optimizer.step()

def eval(model, test_loader, device):
    model.eval()
    model.to(device)

    num_samples = 0
    num_correct = 0

    for inputs, targets in tqdm(test_loader, desc="eval", leave=False):
        # Move the data from CPU to GPU
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Inference
        outputs = model(inputs)

        # Convert logits to class indices
        outputs = outputs.argmax(dim=1)

        # Update metrics
        num_samples += targets.size(0)
        num_correct += (outputs == targets).sum()

    return (num_correct / num_samples * 100).item()

debug_outputs = []

def get_layer_inout(module, input, output):
    debug_outputs.append(output.cpu().detach().numpy())

def register_hooks_for_model(model):
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (BaseConvModule)):
            print(name)
            if name == "feature.0":
                hook = module.register_forward_hook(get_layer_inout)
                hooks.append(hook)
    return hooks

def save_array_to_binary_file(array, filename):
    """
    Save an N-dimensional int32 NumPy array to a binary file for SpinalHDL simulation.
    Header layout: [ndim (int32), dim_0..dim_{n-1} (int32), flattened data (int32)].
    """
    dims = array.shape
    ndims = len(dims)
    with open(filename, 'wb') as f:
        np.array([ndims], dtype=np.int32).tofile(f)
        np.array(dims, dtype=np.int32).tofile(f)
        array.ravel().tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize and export trained FireFly-S SNN parameters")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained QAT checkpoint (.pth.tar)")
    parser.add_argument("--export-dir", type=str, default="./saved_params/exported", help="Output directory for exported tensors")
    parser.add_argument("--q-bits", type=int, default=4, help="Quantization bit-width (default: 4)")
    parser.add_argument("--batch-size", type=int, default=256, help="Evaluation batch size")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    args = parser.parse_args()

    setup_seed(args.seed)

    print("==> Preparing data...")
    train_loader, test_loader, _, _ = get_cifar10_data(batch_size=args.batch_size)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print("==> Building model...")
    model = SNN7(
        dataset='cifar10',
        layer_by_layer=False,
        step=4,
        node_type=MultiLIFNode,
        threshold=0.5,
    )
    model.to(device)

    print("==> Preparing quantization...")
    quant_utils.prepare(
        model,
        inplace=True,
        q_bits=args.q_bits,
        q_type="S",
        q_level="C",
        observer="LSQ",
        bn_fuse_calib=True,
        pretrained=False,
        qaft=False,
    )
    model.to(device)

    print("==> Loading checkpoint...")
    os.makedirs(args.export_dir, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    quant_utils.stat_fire_rate(model, inplace=True)

    print("==> Converting quantized model...")
    info = quant_utils.convert(model, inplace=True)
    print(json.dumps(info, indent=4))

    for name, param in model.state_dict().items():
        layer_name = name.replace('.', '_')
        np.save(os.path.join(args.export_dir, f'{layer_name}.npy'), param.cpu().numpy())

    # Export SpinalHDL-ready int32 binary parameter files (scala_weight_i / bias_i / thres_i.bin)
    state = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    conv_prefixes = sorted(
        {k.rsplit('.conv.weight', 1)[0] for k in state if k.endswith('.conv.weight') and k != 'feature.0.conv.weight'},
        key=lambda p: int(p.split('.')[1]) if '.' in p and p.split('.')[1].isdigit() else 0,
    )
    export_idx = 0
    for prefix in conv_prefixes:
        w = state[f'{prefix}.conv.weight'].astype(np.int32)
        b = state[f'{prefix}.conv.bias'].astype(np.int32)
        th = state[f'{prefix}.node.threshold'].astype(np.int32)
        save_array_to_binary_file(w, os.path.join(args.export_dir, f'scala_weight_{export_idx}.bin'))
        save_array_to_binary_file(b, os.path.join(args.export_dir, f'scala_bias_{export_idx}.bin'))
        save_array_to_binary_file(th, os.path.join(args.export_dir, f'scala_thres_{export_idx}.bin'))
        export_idx += 1

    if 'fc.1.linear.weight' in state and 'fc.1.linear.bias' in state:
        fc_w = state['fc.1.linear.weight'].astype(np.int32)
        fc_b = state['fc.1.linear.bias'].astype(np.int32)
        if conv_prefixes:
            last_co = state[f'{conv_prefixes[-1]}.conv.weight'].shape[0]
            spatial = fc_w.shape[1] // last_co
            k = int(round(spatial ** 0.5))
            if k * k * last_co == fc_w.shape[1]:
                fc_w = fc_w.reshape(fc_w.shape[0], last_co, k, k)
        save_array_to_binary_file(fc_w, os.path.join(args.export_dir, f'scala_weight_{export_idx}.bin'))
        save_array_to_binary_file(fc_b, os.path.join(args.export_dir, f'scala_bias_{export_idx}.bin'))

    quant_utils.stat_fire_rate(model, inplace=True)

    hooks = register_hooks_for_model(model)
    model.eval()
    model.to(device)
    data, _ = next(iter(test_loader))
    _ = model(data.to(device))
    save_array_to_binary_file(
        np.array(debug_outputs).astype(np.int32),
        os.path.join(args.export_dir, "scala_input.bin"),
    )
    for hook in hooks:
        hook.remove()

    print("==> Evaluating quantized model...")
    eval_acc = eval(model, test_loader, device)
    print(f"==> Quantized model accuracy: {eval_acc:.2f}%")

    fire_rate = quant_utils.get_fire_rate(model)
    print("==> Quantized model fire rate:")
    for key, value in fire_rate.items():
        print(f"{key}: {value.mean() * 100:.2f}%")
