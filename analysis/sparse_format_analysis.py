import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def generate_sparse_matrix(d1: int, d2: int, d3: int, d4: int, sparsity: float, data_width: int) -> np.ndarray:
    total_elements = d1 * d2 * d3 * d4
    non_zero_elements = int(total_elements * (1.0 - sparsity))
    data = np.zeros(total_elements, dtype=int)
    if non_zero_elements > 0:
        indices = np.random.choice(total_elements, non_zero_elements, replace=False)
        data[indices] = np.random.randint(-(1 << (data_width - 1)), 1 << (data_width - 1), non_zero_elements)
    return data.reshape((d1, d2, d3, d4))


def calculate_coo_storage(matrix4d: np.ndarray, data_width: int) -> float:
    d1_idx, d2_idx, d3_idx, d4_idx = np.nonzero(matrix4d)
    d1, d2, d3, d4 = matrix4d.shape
    nnz = len(d1_idx)
    return (
        nnz * (max(1.0, np.log2(d1)) + max(1.0, np.log2(d2)) + max(1.0, np.log2(d3)) + max(1.0, np.log2(d4)))
        + nnz * data_width
    )


def calculate_csr_storage(matrix4d: np.ndarray, data_width: int) -> float:
    d1_idx, d2_idx, d3_idx, d4_idx = np.nonzero(matrix4d)
    d1, d2, d3, d4 = matrix4d.shape
    nnz = len(d1_idx)
    d4_ptr = np.zeros(d4 + 1, dtype=int)
    np.add.at(d4_ptr, d4_idx + 1, 1)
    np.cumsum(d4_ptr, out=d4_ptr)
    return (
        nnz * (max(1.0, np.log2(d1)) + max(1.0, np.log2(d2)) + max(1.0, np.log2(d3)))
        + len(d4_ptr) * np.log2(max(int(d4_ptr.max()), 2))
        + nnz * data_width
    )


def calculate_bitmap_storage(matrix4d: np.ndarray, data_width: int) -> float:
    nnz = int(np.count_nonzero(matrix4d))
    return float(matrix4d.size + nnz * data_width)


def calculate_dense_storage(matrix4d: np.ndarray, data_width: int) -> float:
    return float(matrix4d.size * data_width)


def total_storage(matrix4d: np.ndarray, kernel4d: np.ndarray, data_width: int):
    return (
        calculate_coo_storage(matrix4d, data_width) + calculate_coo_storage(kernel4d, data_width),
        calculate_csr_storage(matrix4d, data_width) + calculate_csr_storage(kernel4d, data_width),
        calculate_bitmap_storage(matrix4d, data_width) + calculate_bitmap_storage(kernel4d, data_width),
        calculate_dense_storage(matrix4d, data_width) + calculate_dense_storage(kernel4d, data_width),
    )


def calculate_coo_csr_throughput(matrix4d: np.ndarray, kernel4d: np.ndarray) -> float:
    md1, md2, _, _ = matrix4d.shape
    kd1, kd2, kd3, kd4 = kernel4d.shape
    assert md2 == kd2
    pad_h, pad_w = (kd3 - 1) // 2, (kd4 - 1) // 2
    padded = np.pad(matrix4d, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    mac = 0
    for t in range(md1):
        patches = np.lib.stride_tricks.sliding_window_view(padded[t], (kd2, kd3, kd4))
        for co in range(kd1):
            mac += int(np.count_nonzero(np.logical_or(patches != 0, kernel4d[co] != 0)))
    return 1.0 / max(mac, 1)


def calculate_bitmap_throughput(matrix4d: np.ndarray, kernel4d: np.ndarray, parallel: int = 32) -> float:
    md1, md2, _, _ = matrix4d.shape
    kd1, kd2, kd3, kd4 = kernel4d.shape
    assert md2 == kd2
    pad_h, pad_w = (kd3 - 1) // 2, (kd4 - 1) // 2
    padded = np.pad(matrix4d, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    mac = 0
    for t in range(md1):
        patches = np.lib.stride_tricks.sliding_window_view(padded[t], (kd2, kd3, kd4))
        for co in range(kd1):
            result = np.logical_and(patches != 0, kernel4d[co] != 0).reshape(-1, parallel)
            counts = np.count_nonzero(result, axis=1)
            mac += int(np.sum(np.where(counts == 0, 1, counts)))
    return 1.0 / max(mac, 1)


def calculate_dense_throughput(matrix4d: np.ndarray, kernel4d: np.ndarray) -> float:
    md1, md2, md3, md4 = matrix4d.shape
    kd1, kd2, kd3, kd4 = kernel4d.shape
    assert md2 == kd2
    return 1.0 / max(kd1 * kd2 * kd3 * kd4 * md3 * md4 * md1, 1)


def run_analysis(parallel: int = 32, data_width: int = 4, seed: int = 0):
    np.random.seed(seed)
    sparsities = np.arange(0.5, 1.0, 0.01)
    input_size = (4, 4, 16, 16)
    kernel_size = (4, 4, 3, 3)

    rows = []
    for sp in sparsities:
        in_mat = generate_sparse_matrix(*input_size, float(sp), data_width)
        k_mat = generate_sparse_matrix(*kernel_size, float(sp), data_width)
        s_coo, s_csr, s_bmp, s_dns = total_storage(in_mat, k_mat, data_width)
        t_coo = calculate_coo_csr_throughput(in_mat, k_mat)
        t_bmp = calculate_bitmap_throughput(in_mat, k_mat, parallel=parallel)
        t_dns = calculate_dense_throughput(in_mat, k_mat)
        rows.append((float(sp), t_coo / s_coo, t_coo / s_csr, t_bmp / s_bmp, t_dns / s_dns))
    return np.array(rows)


def plot_results(arr: np.ndarray, output_path: str = "sparse_format_comparison.pdf"):
    sp, coo, csr, bmp, dns = arr.T
    plt.figure(figsize=(8, 6))
    plt.plot(sp, coo, label="COO", marker="o")
    plt.plot(sp, csr, label="CSR", marker="s")
    plt.plot(sp, bmp, label="Bitmap", marker="^")
    plt.plot(sp, dns, label="Dense", marker="x")
    plt.xlabel("Sparsity (#zero elements / #total elements)", fontsize=14, labelpad=10)
    plt.ylabel("Throughput-to-Storage Ratio (1 / clk / bit)", fontsize=14, labelpad=10)
    plt.yscale("log")
    plt.legend(prop={"size": 12})
    plt.grid(True)

    ax = plt.gca()
    inset_ax = inset_axes(ax, width=2, height=2, loc="upper right", borderpad=1)
    inset_ax.plot(sp, coo, marker="o")
    inset_ax.plot(sp, csr, marker="s")
    inset_ax.plot(sp, bmp, marker="^")
    inset_ax.plot(sp, dns, marker="x")
    inset_ax.set_xlim(0.95, 1.0)
    inset_ax.set_ylim(1e-9, 1e-6)
    inset_ax.set_yscale("log")
    inset_ax.grid(True)
    inset_ax.set_xticks([])
    inset_ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    print(f"Saved sparse format analysis plot to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate COO, CSR, Bitmap, and Dense throughput-to-storage tradeoffs (FireFly-S Section III-B)"
    )
    parser.add_argument("--parallel", type=int, default=32, help="Bitmap detector parallelism (default: 32)")
    parser.add_argument("--data-width", type=int, default=4, help="Weight bit-width (default: 4)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output", type=str, default="sparse_format_comparison.pdf", help="Output figure path")
    args = parser.parse_args()

    results = run_analysis(parallel=args.parallel, data_width=args.data_width, seed=args.seed)
    plot_results(results, output_path=args.output)
