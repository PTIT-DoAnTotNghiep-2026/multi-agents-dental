"""Script xuất hình ảnh đồ họa chất lượng cao (300 DPI) cho Bảng Ma trận và Biểu đồ Chủ đề.

Mô phỏng chính xác phong cách thiết kế báo cáo/luận văn:
- Hình 4: Bảng ma trận nhiệt (Heatmap Table) số đoạn văn theo nguồn và chủ đề.
- Hình 1: Biểu đồ thanh xếp chồng (Stacked Bar Chart) theo nhóm chủ đề và tỷ lệ tiếng Việt.
"""

import os
import sys
import shutil
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Cấu hình font chữ hỗ trợ tiếng Việt
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'Tahoma', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "data/reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PNG_OUTPUT = OUTPUT_DIR / "topic_matrix_distribution.png"
ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "data/reports/artifacts"))

# 1. DỮ LIỆU THỰC TẾ
sources = [
    "QĐ 3108 (Bộ Y Tế)",
    "MSD Manual Nha khoa",
    "Giáo trình Cắn khớp (RHM1)",
    "Dental Public Health (DPH)",
    "Europe PMC / PubMed"
]

topics = [
    "Cắn khớp\n& TMJ",
    "Cấp cứu &\nChấn thương",
    "Răng &\nTủy răng",
    "Nha chu &\nQuanh răng",
    "Niêm mạc &\nNước bọt",
    "Răng khôn\n& Phẫu thuật",
    "Nha khoa\nDự phòng"
]

data = np.array([
    [68,   534,  291,  91,   484,  193,  26],    # QĐ 3108
    [126,  211,  124,  125,  261,  206,  89],    # MSD Manual
    [441,  23,   7,    40,   10,   21,   3],     # RHM1
    [10,   20,   153,  136,  15,   12,   570],   # DPH
    [1186, 1135, 3216, 4329, 3118, 1859, 1290]   # Europe PMC
])

# Tính toán phân bố Ngôn ngữ cho biểu đồ thanh (Hình 1)
# Nguồn Tiếng Việt = QĐ 3108 + MSD Manual + RHM1
vn_counts = data[0] + data[1] + data[2]
total_counts = np.sum(data, axis=0)
en_counts = total_counts - vn_counts

topic_names_clean = [
    "Cắn khớp & TMJ",
    "Cấp cứu & Chấn thương",
    "Răng & Tủy răng",
    "Nha chu & Quanh răng",
    "Niêm mạc & Nước bọt",
    "Răng khôn & Phẫu thuật",
    "Nha khoa Dự phòng"
]

# Sắp xếp theo tổng số lượng giảm dần cho biểu đồ thanh
sort_idx = np.argsort(total_counts)[::-1]


def render_combined_figure():
    fig = plt.figure(figsize=(13, 14), dpi=300, facecolor='#ffffff')
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.38)

    # =========================================================================
    # PHẦN 1: HÌNH 4 - BẢNG MA TRẬN NHIỆT (HEATMAP TABLE)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor('#ffffff')

    # Chuyển đổi dữ liệu sang thang Log để tính màu nền
    log_data = np.log10(data + 1)
    norm = mcolors.Normalize(vmin=np.min(log_data), vmax=np.max(log_data))
    cmap = plt.cm.Blues

    # Vẽ các ô heatmap
    n_rows, n_cols = data.shape
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            bg_color = cmap(norm(log_data[i, j]) * 0.85 + 0.15)
            # Tạo ô hình chữ nhật có viền trắng tinh tế
            rect = plt.Rectangle(
                (j - 0.47, i - 0.44), 0.94, 0.88,
                facecolor=bg_color,
                edgecolor='#ffffff',
                linewidth=2.5,
                clip_on=False
            )
            ax1.add_patch(rect)

            # Màu chữ: trắng trên nền xanh đậm, xanh đậm trên nền xanh nhạt
            intensity = norm(log_data[i, j])
            text_color = '#ffffff' if intensity > 0.55 else '#0f172a'
            val_str = f"{val:,}".replace(",", ".")
            ax1.text(
                j, i, val_str,
                ha='center', va='center',
                fontsize=11.5, fontweight='bold',
                color=text_color
            )

    ax1.set_xlim(-0.6, n_cols - 0.4)
    ax1.set_ylim(n_rows - 0.4, -0.6)

    # Nhãn trục X (Cột Topic)
    ax1.set_xticks(range(n_cols))
    ax1.set_xticklabels(topics, fontsize=11, fontweight='semibold', color='#1e293b')
    ax1.xaxis.tick_top()

    # Nhãn trục Y (Hàng Nguồn)
    ax1.set_yticks(range(n_rows))
    ax1.set_yticklabels(sources, fontsize=11.5, fontweight='semibold', color='#1e293b')

    # Bỏ các đường khung bao quanh
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.tick_params(axis='both', which='both', length=0, pad=10)

    # Tiêu đề & Chú thích Hình 4
    ax1.set_title(
        "Hình 4. Số đoạn văn theo nguồn và nhóm chủ đề thực tế\n",
        fontsize=14.5, fontweight='bold', color='#0f172a', pad=25
    )
    ax1.text(
        0.5, -0.12,
        "Màu ô: mật độ số đoạn văn (thang logarit). Dữ liệu 24.803 chunks thực nghiệm trên Qdrant Engine.",
        ha='center', va='center', transform=ax1.transAxes,
        fontsize=10, fontstyle='italic', color='#64748b'
    )

    # =========================================================================
    # PHẦN 2: HÌNH 1 - BIỂU ĐỒ THANH XẾP CHỒNG (STACKED BAR CHART)
    # =========================================================================
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor('#ffffff')

    y_pos = np.arange(len(topics))
    sorted_topics = [topic_names_clean[i] for i in sort_idx]
    sorted_vn = vn_counts[sort_idx]
    sorted_en = en_counts[sort_idx]
    sorted_tot = total_counts[sort_idx]

    bar_height = 0.52

    # Vẽ thanh Tiếng Việt (Màu xanh dương đậm)
    bars_vn = ax2.barh(
        y_pos, sorted_vn,
        height=bar_height,
        color='#2563eb',
        label='Tiếng Việt (Bộ Y Tế, MSD, RHM1)'
    )

    # Vẽ thanh Tiếng Anh (Màu xanh ngọc Emerald)
    bars_en = ax2.barh(
        y_pos, sorted_en,
        left=sorted_vn,
        height=bar_height,
        color='#10b981',
        label='Tiếng Anh (Europe PMC, DPH)'
    )

    # Ghi chú thích số liệu ở đuôi mỗi thanh
    max_val = np.max(sorted_tot)
    for i, (tot, vn) in enumerate(zip(sorted_tot, sorted_vn)):
        tot_str = f"{tot:,}".replace(",", ".")
        vn_str = f"{vn:,}".replace(",", ".")
        ax2.text(
            tot + (max_val * 0.015), i,
            f"{tot_str}  (tiếng Việt: {vn_str})",
            va='center', ha='left',
            fontsize=10.5, fontweight='bold', color='#1e293b'
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sorted_topics, fontsize=11.5, fontweight='semibold', color='#1e293b')
    ax2.invert_yaxis()  # Giá trị lớn nhất nằm ở trên cùng

    ax2.set_xlim(0, max_val * 1.32)
    ax2.set_xlabel("Số lượng đoạn văn (Chunks)", fontsize=11, fontweight='semibold', color='#475569', labelpad=10)

    # Đường lưới mờ trục X
    ax2.grid(axis='x', linestyle='--', alpha=0.35, color='#94a3b8')
    ax2.set_axisbelow(True)

    # Bỏ khung viền
    for spine in ['top', 'right', 'left']:
        ax2.spines[spine].set_visible(False)
    ax2.spines['bottom'].set_color('#cbd5e1')

    # Legend & Tiêu đề Hình 1
    ax2.legend(loc='lower right', frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', fontsize=10.5)
    ax2.set_title(
        "Hình 1. Số đoạn văn theo nhóm chủ đề và phân bố ngôn ngữ\n",
        fontsize=14.5, fontweight='bold', color='#0f172a', pad=20
    )

    # Lưu hình ảnh độ nét cao
    plt.savefig(PNG_OUTPUT, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"[✓] Đã xuất thành công hình ảnh tại: {PNG_OUTPUT}")

    # Copy vào thư mục artifact nếu tồn tại
    if ARTIFACT_DIR.exists():
        dest = ARTIFACT_DIR / "topic_matrix_distribution.png"
        shutil.copy2(PNG_OUTPUT, dest)
        print(f"[✓] Đã đồng bộ vào artifact: {dest}")


if __name__ == "__main__":
    render_combined_figure()

