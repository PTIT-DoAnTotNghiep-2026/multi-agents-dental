"""Script xuất hình ảnh đồ họa chất lượng cao (300 DPI) cho Tập Dữ Liệu Huấn Luyện Agent 1.

Mô phỏng chính xác phong cách thiết kế báo cáo/luận văn:
- Hình 4: Bảng ma trận nhiệt (Heatmap Table) số mẫu theo Kịch bản lâm sàng và Cấp độ Triage.
- Hình 1: Biểu đồ thanh xếp chồng (Stacked Bar Chart) theo nhóm tình huống và tỷ lệ mức độ khẩn cấp.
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
PNG_OUTPUT = OUTPUT_DIR / "agent1_dataset_matrix_distribution.png"
ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "data/reports/artifacts"))

# 1. DANH SÁCH HÀNG (Kịch bản lâm sàng thực tế trong 1.353 mẫu)
scenarios = [
    "Sưng phù mặt & Áp-xe sâu",
    "Chèn ép đường thở & Khó nuốt",
    "Xuất huyết sau nhổ & Máu không cầm",
    "Chấn thương hàm & Bật răng (Avulsion)",
    "Khít hàm (Trismus) & Trật khớp TMJ",
    "Bệnh lý Răng, Tủy & Nha chu thường",
    "Chỉnh nha & Thẩm mỹ nha khoa",
    "Thông tin Giá, Giờ khám & Đặt hẹn"
]

# 2. DANH SÁCH CỘT (Cấp độ Triage theo Bộ Y Tế & ADA)
columns = [
    "Tối khẩn cấp\n(Critical)",
    "Khẩn cấp\ntrong ngày\n(Urgent)",
    "Khám\nthường quy\n(Routine)",
    "Tra cứu\ndịch vụ\n(Service)"
]

# 3. MA TRẬN DỮ LIỆU CHÍNH XÁC (8 hàng x 4 cột = 1.353 mẫu)
data = np.array([
    [432,  32,  42,   0],    # Sưng phù mặt & Áp-xe sâu (506)
    [180,   0,   0,   0],    # Chèn ép đường thở & Khó nuốt (180)
    [ 24,   0,   0,   0],    # Xuất huyết sau nhổ & Không cầm (24)
    [ 36,  96,   0,   0],    # Chấn thương hàm & Bật răng (132)
    [  0, 112,   0,   0],    # Khít hàm (Trismus) & Trật khớp TMJ (112)
    [  0,  16,  84,   0],    # Bệnh lý Răng, Tủy & Nha chu thường (100)
    [ 24,  16, 147,   0],    # Chỉnh nha & Thẩm mỹ nha khoa (187)
    [  0,   0,   0, 112]     # Thông tin Giá, Giờ khám & Đặt hẹn (112)
])

# Tính tổng
row_totals = np.sum(data, axis=1)
col_totals = np.sum(data, axis=0)  # [696, 272, 273, 112]

# Sắp xếp cho biểu đồ thanh (Hình 1)
sort_idx = np.argsort(row_totals)[::-1]


def render_agent1_figure():
    fig = plt.figure(figsize=(13.5, 15), dpi=300, facecolor='#ffffff')
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0], hspace=0.38)

    # =========================================================================
    # PHẦN 1: HÌNH 4 - BẢNG MA TRẬN NHIỆT (HEATMAP TABLE)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor('#ffffff')

    # Thang màu Logarit
    log_data = np.log10(data + 1)
    norm = mcolors.Normalize(vmin=0, vmax=np.max(log_data))
    cmap = plt.cm.Blues

    n_rows, n_cols = data.shape
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            if val == 0:
                bg_color = '#f8fafc'
                text_color = '#94a3b8'
                val_str = "-"
            else:
                intensity = norm(log_data[i, j])
                bg_color = cmap(intensity * 0.82 + 0.18)
                text_color = '#ffffff' if intensity > 0.52 else '#0f172a'
                val_str = f"{val:,}".replace(",", ".")

            rect = plt.Rectangle(
                (j - 0.47, i - 0.44), 0.94, 0.88,
                facecolor=bg_color,
                edgecolor='#ffffff',
                linewidth=2.5,
                clip_on=False
            )
            ax1.add_patch(rect)

            ax1.text(
                j, i, val_str,
                ha='center', va='center',
                fontsize=12, fontweight='bold',
                color=text_color
            )

    ax1.set_xlim(-0.6, n_cols - 0.4)
    ax1.set_ylim(n_rows - 0.4, -0.6)

    # Nhãn cột (Triage levels)
    ax1.set_xticks(range(n_cols))
    ax1.set_xticklabels(columns, fontsize=11.5, fontweight='semibold', color='#1e293b')
    ax1.xaxis.tick_top()

    # Nhãn hàng (Kịch bản lâm sàng)
    ax1.set_yticks(range(n_rows))
    ax1.set_yticklabels(scenarios, fontsize=11, fontweight='semibold', color='#1e293b')

    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.tick_params(axis='both', which='both', length=0, pad=10)

    # Tiêu đề & Chú thích Hình 4
    ax1.set_title(
        "Hình 4. Số mẫu huấn luyện Agent 1 theo nhóm tình huống và cấp độ Triage\n",
        fontsize=14.5, fontweight='bold', color='#0f172a', pad=25
    )
    ax1.text(
        0.5, -0.10,
        "Màu ô: mật độ số mẫu (thang logarit). Ký hiệu '-' thể hiện tình huống không thuộc cấp độ tương ứng. Tổng: 1.353 mẫu SFT.",
        ha='center', va='center', transform=ax1.transAxes,
        fontsize=10, fontstyle='italic', color='#64748b'
    )

    # =========================================================================
    # PHẦN 2: HÌNH 1 - BIỂU ĐỒ THANH XẾP CHỒNG (STACKED BAR CHART)
    # =========================================================================
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor('#ffffff')

    y_pos = np.arange(len(scenarios))
    sorted_scenarios = [scenarios[i] for i in sort_idx]
    sorted_crit = data[sort_idx, 0]
    sorted_urg = data[sort_idx, 1]
    sorted_rout = data[sort_idx, 2]
    sorted_serv = data[sort_idx, 3]
    sorted_tot = row_totals[sort_idx]

    bar_height = 0.55

    # Màu sắc phân cấp lâm sàng chuẩn:
    # Critical: Đỏ tươi / Rose
    # Urgent: Vàng cam / Amber
    # Routine: Xanh lam / Blue
    # Service: Xanh ngọc / Teal
    color_crit = '#e11d48'
    color_urg = '#f59e0b'
    color_rout = '#2563eb'
    color_serv = '#10b981'

    # Vẽ thanh xếp chồng
    b_crit = ax2.barh(y_pos, sorted_crit, height=bar_height, color=color_crit, label='Tối khẩn cấp (Critical: 696)')
    b_urg = ax2.barh(y_pos, sorted_urg, left=sorted_crit, height=bar_height, color=color_urg, label='Khẩn cấp trong ngày (Urgent: 272)')
    b_rout = ax2.barh(y_pos, sorted_rout, left=sorted_crit + sorted_urg, height=bar_height, color=color_rout, label='Khám thường quy (Routine: 273)')
    b_serv = ax2.barh(y_pos, sorted_serv, left=sorted_crit + sorted_urg + sorted_rout, height=bar_height, color=color_serv, label='Tra cứu dịch vụ (Service: 112)')

    max_val = np.max(sorted_tot)
    for i, tot in enumerate(sorted_tot):
        tot_str = f"{tot:,}".replace(",", ".")
        # Tạo chi tiết ngắn
        c = sorted_crit[i]
        u = sorted_urg[i]
        r = sorted_rout[i]
        s = sorted_serv[i]
        details = []
        if c > 0: details.append(f"C:{c}")
        if u > 0: details.append(f"U:{u}")
        if r > 0: details.append(f"R:{r}")
        if s > 0: details.append(f"S:{s}")
        detail_str = f"({', '.join(details)})"

        ax2.text(
            tot + (max_val * 0.015), i,
            f"{tot_str}  {detail_str}",
            va='center', ha='left',
            fontsize=10.5, fontweight='bold', color='#1e293b'
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sorted_scenarios, fontsize=11, fontweight='semibold', color='#1e293b')
    ax2.invert_yaxis()

    ax2.set_xlim(0, max_val * 1.30)
    ax2.set_xlabel("Số lượng mẫu huấn luyện (Samples)", fontsize=11, fontweight='semibold', color='#475569', labelpad=10)

    ax2.grid(axis='x', linestyle='--', alpha=0.35, color='#94a3b8')
    ax2.set_axisbelow(True)

    for spine in ['top', 'right', 'left']:
        ax2.spines[spine].set_visible(False)
    ax2.spines['bottom'].set_color('#cbd5e1')

    ax2.legend(loc='lower right', frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', fontsize=10)
    ax2.set_title(
        "Hình 1. Phân bố 1.353 mẫu huấn luyện Agent 1 theo nhóm tình huống và mức độ khẩn cấp\n",
        fontsize=14.5, fontweight='bold', color='#0f172a', pad=20
    )

    plt.savefig(PNG_OUTPUT, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"[✓] Đã xuất thành công hình ảnh tại: {PNG_OUTPUT}")

    if ARTIFACT_DIR.exists():
        dest = ARTIFACT_DIR / "agent1_dataset_matrix_distribution.png"
        shutil.copy2(PNG_OUTPUT, dest)
        print(f"[✓] Đã đồng bộ vào artifact: {dest}")


if __name__ == "__main__":
    render_agent1_figure()

