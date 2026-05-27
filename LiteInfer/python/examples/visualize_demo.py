"""
LiteInfer 可视化数学建模演示

用 matplotlib 可视化展示每个神经网络算子的数学过程：
1. 全连接层（矩阵乘法可视化）
2. ReLU 激活函数（函数曲线 + 数据变换）
3. 2D 卷积（滑窗过程可视化）
4. 最大池化（区域取最大值可视化）
5. 完整网络前向传播（数据流可视化）

运行前提:
    pip install numpy matplotlib

使用方式:
    python visualize_demo.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import matplotlib
    matplotlib.use('Agg')  # 非交互后端，只保存文件不弹窗
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import LinearSegmentedColormap
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Please install matplotlib: pip install matplotlib")

from liteinfer import LiteInfer


# ============================================================================
# 配色方案
# ============================================================================

# 自定义红蓝配色（负数蓝色，正数红色）
def get_diverging_cmap():
    """创建红蓝发散配色"""
    colors = ['#2166ac', '#67a9cf', '#d1e5f0', '#f7f7f7', '#fddbc7', '#ef8a62', '#b2182b']
    return LinearSegmentedColormap.from_list('RdBu_custom', colors, N=256)


def annotate_matrix(ax, matrix, title="", fmt=".1f"):
    """在热力图上标注数值"""
    rows, cols = matrix.shape
    for i in range(rows):
        for j in range(cols):
            val = matrix[i, j]
            color = 'white' if abs(val) > (np.max(np.abs(matrix)) * 0.6) else 'black'
            ax.text(j, i, f'{val:{fmt}}', ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')


# ============================================================================
# 可视化 1: 全连接层（矩阵乘法）
# ============================================================================

def visualize_linear(engine):
    """可视化全连接层的矩阵乘法过程"""
    print("\n[Visualizing Linear Layer...]")

    # 输入数据
    input_data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    weight = np.array([
        [1.0, 0.5, 0.0, 0.0],
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 1.0, 0.5],
    ], dtype=np.float32)
    bias = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    # 执行推理
    output = engine.linear_forward(input_data, weight, bias)

    # 计算中间结果：input @ weight.T
    matmul_result = input_data @ weight.T

    # 可视化
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5))
    fig.suptitle('Linear Layer: output = input × weight^T + bias',
                 fontsize=14, fontweight='bold', y=1.02)

    cmap = get_diverging_cmap()

    # 输入矩阵
    ax = axes[0]
    im = ax.imshow(input_data, cmap=cmap, aspect='auto', vmin=-4, vmax=4)
    annotate_matrix(ax, input_data)
    ax.set_title(f'Input\n{input_data.shape}', fontsize=10)
    ax.set_yticks([0])
    ax.set_yticklabels(['batch=0'])
    ax.set_xticks(range(4))
    ax.set_xticklabels(['f0', 'f1', 'f2', 'f3'])

    # 乘号
    ax = axes[1]
    ax.text(0.5, 0.5, '×', ha='center', va='center', fontsize=36,
            fontweight='bold', color='#333333', transform=ax.transAxes)
    ax.text(0.5, 0.15, 'weight^T', ha='center', va='center', fontsize=10,
            color='#666666', transform=ax.transAxes)
    ax.axis('off')

    # 权重矩阵
    ax = axes[2]
    im = ax.imshow(weight, cmap=cmap, aspect='auto', vmin=-1, vmax=1)
    annotate_matrix(ax, weight)
    ax.set_title(f'Weight\n{weight.shape}', fontsize=10)
    ax.set_yticks(range(3))
    ax.set_yticklabels(['out0', 'out1', 'out2'])
    ax.set_xticks(range(4))
    ax.set_xticklabels(['f0', 'f1', 'f2', 'f3'])

    # 等号和偏置
    ax = axes[3]
    ax.text(0.5, 0.7, '=', ha='center', va='center', fontsize=36,
            fontweight='bold', color='#333333', transform=ax.transAxes)
    ax.text(0.5, 0.25, f'+ bias {bias}', ha='center', va='center', fontsize=9,
            color='#666666', transform=ax.transAxes)
    ax.axis('off')

    # 输出矩阵
    ax = axes[4]
    im = ax.imshow(output, cmap=cmap, aspect='auto', vmin=-4, vmax=4)
    annotate_matrix(ax, output)
    ax.set_title(f'Output\n{output.shape}', fontsize=10)
    ax.set_yticks([0])
    ax.set_yticklabels(['batch=0'])
    ax.set_xticks(range(3))
    ax.set_xticklabels(['out0', 'out1', 'out2'])

    plt.tight_layout()
    plt.savefig('visualize_linear.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: visualize_linear.png")


# ============================================================================
# 可视化 2: ReLU 激活函数
# ============================================================================

def visualize_relu(engine):
    """可视化 ReLU 激活函数"""
    print("\n[Visualizing ReLU Activation...]")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('ReLU Activation: output = max(0, input)',
                 fontsize=14, fontweight='bold', y=1.02)

    # 左图：ReLU 函数曲线
    ax = axes[0]
    x = np.linspace(-3, 3, 100)
    y = np.maximum(0, x)
    ax.plot(x, y, 'b-', linewidth=3, label='ReLU(x) = max(0, x)')
    ax.plot(x, x, 'k--', linewidth=1, alpha=0.5, label='y = x (identity)')
    ax.fill_between(x, 0, y, alpha=0.2, color='blue')
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.axvline(x=0, color='gray', linewidth=0.5)
    ax.set_xlabel('Input (x)', fontsize=11)
    ax.set_ylabel('Output', fontsize=11)
    ax.set_title('ReLU Function Curve', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-1, 4)

    # 中图：数据变换前后的散点图
    ax = axes[1]
    input_vals = np.array([-2.5, -1.8, -1.0, -0.5, 0.0, 0.3, 1.0, 1.5, 2.0, 2.8])
    output_vals = np.maximum(0, input_vals)

    # 画变换箭头
    for i in range(len(input_vals)):
        color = '#b2182b' if input_vals[i] < 0 else '#2166ac'
        ax.annotate('', xy=(i, output_vals[i]), xytext=(i, input_vals[i]),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    ax.scatter(range(len(input_vals)), input_vals, c='#2166ac', s=80,
               zorder=5, label='Input', edgecolors='white', linewidth=1.5)
    ax.scatter(range(len(input_vals)), output_vals, c='#b2182b', s=80,
               zorder=5, label='Output', edgecolors='white', linewidth=1.5, marker='s')
    ax.axhline(y=0, color='gray', linewidth=1, linestyle='--')
    ax.set_xlabel('Element Index', fontsize=11)
    ax.set_ylabel('Value', fontsize=11)
    ax.set_title('Data Transformation', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 右图：热力图对比
    ax = axes[2]
    input_2d = np.array([[-2, -1, 0, 1, 2],
                          [-3, 1, -1, 2, -2],
                          [0, -2, 3, -1, 1]], dtype=np.float32)
    output_2d = np.maximum(0, input_2d)

    # 拼接输入和输出
    combined = np.vstack([input_2d, np.full((1, 5), np.nan), output_2d])

    cmap = get_diverging_cmap()
    im = ax.imshow(combined, cmap=cmap, vmin=-3, vmax=3, aspect='auto')

    # 标注数值
    for i in range(combined.shape[0]):
        for j in range(combined.shape[1]):
            val = combined[i, j]
            if np.isnan(val):
                continue
            color = 'white' if abs(val) > 1.5 else 'black'
            ax.text(j, i, f'{val:.0f}', ha='center', va='center',
                    fontsize=11, color=color, fontweight='bold')

    ax.set_yticks([0, 1, 2, 4, 5, 6])
    ax.set_yticklabels(['in: -2', 'in: -3', 'in: 0', 'out: 0', 'out: 0', 'out: 0'],
                       fontsize=9)

    # 添加分隔线
    ax.axhline(y=3, color='white', linewidth=3)
    ax.text(-0.8, 1.5, 'INPUT', ha='center', va='center', fontsize=10,
            fontweight='bold', color='#2166ac', rotation=90)
    ax.text(-0.8, 5, 'OUTPUT', ha='center', va='center', fontsize=10,
            fontweight='bold', color='#b2182b', rotation=90)

    ax.set_title('2D Tensor: Before vs After', fontsize=12)
    plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    plt.savefig('visualize_relu.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: visualize_relu.png")


# ============================================================================
# 可视化 3: 2D 卷积
# ============================================================================

def visualize_conv2d(engine):
    """可视化 2D 卷积的滑窗过程"""
    print("\n[Visualizing 2D Convolution...]")

    # 输入 5x5
    input_data = np.array([[[[1, 2, 3, 4, 5],
                              [6, 7, 8, 9, 10],
                              [11, 12, 13, 14, 15],
                              [16, 17, 18, 19, 20],
                              [21, 22, 23, 24, 25]]]], dtype=np.float32)

    # 边缘检测核 3x3
    kernel = np.array([[[[0, 1, 0],
                          [1, -4, 1],
                          [0, 1, 0]]]], dtype=np.float32)

    # 执行卷积
    output = engine.conv2d(input_data, kernel, stride=(1, 1), padding=(0, 0))

    fig = plt.figure(figsize=(16, 5))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1.2, 0.6, 0.8, 1.2])

    cmap = get_diverging_cmap()

    # 输入矩阵
    ax0 = fig.add_subplot(gs[0])
    input_2d = input_data[0, 0]
    im0 = ax0.imshow(input_2d, cmap='Blues', vmin=0, vmax=25)
    for i in range(5):
        for j in range(5):
            ax0.text(j, i, f'{input_2d[i,j]:.0f}', ha='center', va='center',
                     fontsize=11, fontweight='bold',
                     color='white' if input_2d[i,j] > 12 else 'black')

    # 画滑窗位置（高亮第一个窗口）
    rect = plt.Rectangle((-0.5, -0.5), 3, 3, linewidth=3,
                          edgecolor='#b2182b', facecolor='none', linestyle='-')
    ax0.add_patch(rect)
    ax0.set_title(f'Input (5×5)\nConv sliding window', fontsize=11)
    ax0.set_xticks(range(5))
    ax0.set_yticks(range(5))

    # 乘号
    ax1 = fig.add_subplot(gs[1])
    ax1.text(0.5, 0.6, '⊗', ha='center', va='center', fontsize=48,
             fontweight='bold', color='#333', transform=ax1.transAxes)
    ax1.text(0.5, 0.25, 'kernel\n3×3', ha='center', va='center', fontsize=10,
             color='#666', transform=ax1.transAxes)
    ax1.axis('off')

    # 卷积核
    ax2 = fig.add_subplot(gs[2])
    kernel_2d = kernel[0, 0]
    im2 = ax2.imshow(kernel_2d, cmap=cmap, vmin=-4, vmax=4)
    for i in range(3):
        for j in range(3):
            val = kernel_2d[i, j]
            color = 'white' if abs(val) > 2 else 'black'
            ax2.text(j, i, f'{val:.0f}', ha='center', va='center',
                     fontsize=14, fontweight='bold', color=color)
    ax2.set_title('Kernel (3×3)\nEdge Detection', fontsize=11)
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))

    # 输出矩阵
    ax3 = fig.add_subplot(gs[3])
    output_2d = output[0, 0]
    im3 = ax3.imshow(output_2d, cmap=cmap, vmin=-20, vmax=20)
    for i in range(output_2d.shape[0]):
        for j in range(output_2d.shape[1]):
            val = output_2d[i, j]
            color = 'white' if abs(val) > 10 else 'black'
            ax3.text(j, i, f'{val:.0f}', ha='center', va='center',
                     fontsize=11, fontweight='bold', color=color)
    ax3.set_title(f'Output ({output_2d.shape[0]}×{output_2d.shape[1]})\nFeature Map', fontsize=11)

    fig.suptitle('2D Convolution: output = conv(input, kernel)',
                 fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig('visualize_conv2d.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: visualize_conv2d.png")

    # 额外：展示单步计算过程
    fig2, axes2 = plt.subplots(1, 4, figsize=(16, 3.5))
    fig2.suptitle('Convolution Step-by-Step: How output[0,0] = 0 is computed',
                  fontsize=13, fontweight='bold', y=1.05)

    # 提取第一个窗口
    window = input_2d[0:3, 0:3]
    product = window * kernel_2d

    # 窗口
    ax = axes2[0]
    im = ax.imshow(window, cmap='Blues', vmin=0, vmax=15)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{window[i,j]:.0f}', ha='center', va='center',
                    fontsize=13, fontweight='bold',
                    color='white' if window[i,j] > 7 else 'black')
    ax.set_title('Window (3×3)', fontsize=11)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    # 乘号
    ax = axes2[1]
    ax.text(0.5, 0.5, '×', ha='center', va='center', fontsize=40,
            fontweight='bold', color='#333', transform=ax.transAxes)
    ax.axis('off')

    # 卷积核
    ax = axes2[2]
    im = ax.imshow(kernel_2d, cmap=cmap, vmin=-4, vmax=4)
    for i in range(3):
        for j in range(3):
            val = kernel_2d[i, j]
            color = 'white' if abs(val) > 2 else 'black'
            ax.text(j, i, f'{val:.0f}', ha='center', va='center',
                    fontsize=13, fontweight='bold', color=color)
    ax.set_title('Kernel (3×3)', fontsize=11)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    # 结果
    ax = axes2[3]
    ax.text(0.5, 0.7, f'Sum = {product.sum():.0f}', ha='center', va='center',
            fontsize=18, fontweight='bold', color='#b2182b', transform=ax.transAxes)

    # 显示逐元素乘法
    detail = f'{window[0,0]:.0f}×{kernel_2d[0,0]:.0f} + {window[0,1]:.0f}×{kernel_2d[0,1]:.0f} + {window[0,2]:.0f}×{kernel_2d[0,2]:.0f}\n'
    detail += f'+ {window[1,0]:.0f}×{kernel_2d[1,0]:.0f} + {window[1,1]:.0f}×{kernel_2d[1,1]:.0f} + {window[1,2]:.0f}×{kernel_2d[1,2]:.0f}\n'
    detail += f'+ {window[2,0]:.0f}×{kernel_2d[2,0]:.0f} + {window[2,1]:.0f}×{kernel_2d[2,1]:.0f} + {window[2,2]:.0f}×{kernel_2d[2,2]:.0f}'
    ax.text(0.5, 0.3, detail, ha='center', va='center', fontsize=9,
            color='#555', transform=ax.transAxes, family='monospace')
    ax.set_title('Element-wise Multiply & Sum', fontsize=11)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig('visualize_conv2d_steps.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: visualize_conv2d_steps.png")


# ============================================================================
# 可视化 4: 最大池化
# ============================================================================

def visualize_maxpool(engine):
    """可视化最大池化过程"""
    print("\n[Visualizing Max Pooling...]")

    input_data = np.array([[[[3, 1, 4, 1],
                              [5, 9, 2, 6],
                              [5, 3, 5, 8],
                              [9, 7, 9, 3]]]], dtype=np.float32)

    output = engine.maxpool(input_data, kernel_size=(2, 2), stride=(2, 2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle('Max Pooling (2×2, stride=2): Each region → Maximum value',
                 fontsize=13, fontweight='bold', y=1.02)

    # 输入
    ax = axes[0]
    input_2d = input_data[0, 0]
    im = ax.imshow(input_2d, cmap='YlOrRd', vmin=0, vmax=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{input_2d[i,j]:.0f}', ha='center', va='center',
                    fontsize=16, fontweight='bold',
                    color='white' if input_2d[i,j] > 6 else 'black')

    # 画4个池化区域
    colors = ['#2166ac', '#b2182b', '#4daf4a', '#ff7f00']
    idx = 0
    for r in range(0, 4, 2):
        for c in range(0, 4, 2):
            rect = plt.Rectangle((c - 0.5, r - 0.5), 2, 2,
                                  linewidth=3, edgecolor=colors[idx],
                                  facecolor='none', linestyle='-')
            ax.add_patch(rect)
            # 标记最大值位置
            window = input_2d[r:r+2, c:c+2]
            max_pos = np.unravel_index(np.argmax(window), window.shape)
            ax.add_patch(plt.Circle((c + max_pos[1], r + max_pos[0]), 0.3,
                                     fill=False, edgecolor=colors[idx], linewidth=3))
            idx += 1

    ax.set_title('Input (4×4)\nColored regions = pooling windows', fontsize=11)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))

    # 输出
    ax = axes[1]
    output_2d = output[0, 0]
    im = ax.imshow(output_2d, cmap='YlOrRd', vmin=0, vmax=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{output_2d[i,j]:.0f}', ha='center', va='center',
                    fontsize=20, fontweight='bold',
                    color='white' if output_2d[i,j] > 6 else 'black')

    # 用颜色标注来源
    for i in range(2):
        for j in range(2):
            rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                  linewidth=3, edgecolor=colors[i * 2 + j],
                                  facecolor='none', linestyle='-')
            ax.add_patch(rect)

    ax.set_title('Output (2×2)\nMax values from each window', fontsize=11)
    ax.set_xticks(range(2))
    ax.set_yticks(range(2))

    plt.tight_layout()
    plt.savefig('visualize_maxpool.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: visualize_maxpool.png")


# ============================================================================
# 可视化 5: 完整网络前向传播
# ============================================================================

def visualize_network(engine):
    """可视化完整网络的前向传播数据流"""
    print("\n[Visualizing Network Forward Pass...]")

    np.random.seed(42)

    # 构建网络
    w1 = np.array([[1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                    [1, 1, 0, 0],
                    [0, 1, 1, 0],
                    [0, 0, 1, 1],
                    [1, 0, 0, 1]], dtype=np.float32) * 0.3
    b1 = np.zeros(8, dtype=np.float32)

    w2 = np.array([[1, 0, 1, 0, 1, 0, 1, 0],
                    [0, 1, 0, 1, 0, 1, 0, 1],
                    [1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.float32) * 0.3
    b2 = np.zeros(3, dtype=np.float32)

    # 输入
    x = np.array([[2.0, -1.0, 3.0, 0.5]])

    # 前向传播
    h1 = engine.linear_forward(x, w1, b1)
    h1_relu = engine.relu(h1)
    output = engine.linear_forward(h1_relu, w2, b2)

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(-0.5, 10)
    ax.set_ylim(-1, 7)
    ax.axis('off')
    fig.suptitle('Neural Network Forward Pass Visualization',
                 fontsize=16, fontweight='bold')

    cmap = get_diverging_cmap()

    def draw_tensor(ax, data, x_pos, y_pos, title, color='#3498db'):
        """绘制张量热力图"""
        if data.ndim == 1:
            data = data.reshape(1, -1)
        rows, cols = data.shape
        cell_w = min(0.6, 4.0 / cols)
        cell_h = 0.4

        for i in range(rows):
            for j in range(cols):
                val = data[i, j]
                norm_val = max(-1, min(1, val / (np.max(np.abs(data)) + 1e-8)))
                if norm_val >= 0:
                    bg_color = plt.cm.Reds(norm_val * 0.8)
                else:
                    bg_color = plt.cm.Blues(-norm_val * 0.8)

                rect = plt.Rectangle((x_pos + j * cell_w, y_pos - i * cell_h),
                                      cell_w - 0.02, cell_h - 0.02,
                                      facecolor=bg_color, edgecolor='white', linewidth=0.5)
                ax.add_patch(rect)
                ax.text(x_pos + j * cell_w + cell_w / 2, y_pos - i * cell_h + cell_h / 2,
                        f'{val:.1f}', ha='center', va='center', fontsize=7,
                        fontweight='bold',
                        color='white' if abs(norm_val) > 0.5 else 'black')

        # 标题
        ax.text(x_pos + cols * cell_w / 2, y_pos + 0.4, title,
                ha='center', va='center', fontsize=10, fontweight='bold', color=color)

    def draw_arrow(ax, x1, y1, x2, y2, label=''):
        """绘制箭头"""
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=2))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.2, label,
                    ha='center', va='center', fontsize=9, color='#e74c3c', fontweight='bold')

    # 绘制各层数据
    draw_tensor(ax, x, 0.2, 4, 'Input\n[1,4]', '#2980b9')
    draw_arrow(ax, 1.8, 3.8, 2.4, 3.8, 'Linear1')
    draw_tensor(ax, h1, 2.5, 4, 'Hidden\n[1,8]', '#27ae60')
    draw_arrow(ax, 4.5, 3.8, 5.1, 3.8, 'ReLU')
    draw_tensor(ax, h1_relu, 5.2, 4, 'After ReLU\n[1,8]', '#e67e22')
    draw_arrow(ax, 7.2, 3.8, 7.8, 3.8, 'Linear2')
    draw_tensor(ax, output, 7.9, 4, 'Output\n[1,3]', '#e74c3c')

    # 底部：数学公式
    formula_y = 1.5
    ax.text(5, formula_y + 1.2, 'Mathematical Model:', ha='center', va='center',
            fontsize=12, fontweight='bold', color='#2c3e50')
    ax.text(5, formula_y + 0.5,
            'h₁ = Linear₁(x) = x × W₁ᵀ + b₁',
            ha='center', va='center', fontsize=11, color='#555', family='monospace')
    ax.text(5, formula_y,
            'h₁_relu = ReLU(h₁) = max(0, h₁)',
            ha='center', va='center', fontsize=11, color='#555', family='monospace')
    ax.text(5, formula_y - 0.5,
            'output = Linear₂(h₁_relu) = h₁_relu × W₂ᵀ + b₂',
            ha='center', va='center', fontsize=11, color='#555', family='monospace')

    # 数据流标注
    ax.text(5, 6.2, f'x={x.tolist()} → h1={np.round(h1,2).tolist()} → ReLU → output={np.round(output,2).tolist()}',
            ha='center', va='center', fontsize=9, color='#888',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', edgecolor='#ccc'))

    plt.tight_layout()
    plt.savefig('visualize_network.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Saved: visualize_network.png")


# ============================================================================
# 主函数
# ============================================================================

def main():
    if not HAS_MATPLOTLIB:
        print("matplotlib is required. Install with: pip install matplotlib")
        return

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    print("=" * 60)
    print("  LiteInfer Mathematical Visualization Demo")
    print("=" * 60)

    try:
        engine = LiteInfer()
    except Exception as e:
        print(f"Error: {e}")
        print("Please build the C library first: build.bat")
        return

    engine.set_log_level(5)  # 关闭日志

    # 运行所有可视化
    visualize_linear(engine)
    visualize_relu(engine)
    visualize_conv2d(engine)
    visualize_maxpool(engine)
    visualize_network(engine)

    print("\n" + "=" * 60)
    print("  All visualizations completed!")
    print("  Generated files:")
    print("    - visualize_linear.png")
    print("    - visualize_relu.png")
    print("    - visualize_conv2d.png")
    print("    - visualize_conv2d_steps.png")
    print("    - visualize_maxpool.png")
    print("    - visualize_network.png")
    print("=" * 60)


if __name__ == "__main__":
    main()