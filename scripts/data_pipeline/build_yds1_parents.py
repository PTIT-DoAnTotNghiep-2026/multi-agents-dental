"""Dedicated, hand-crafted Parent-Unit Builder for YDS1 (Phẫu thuật miệng Tập 1 — ĐH Y Dược TP.HCM).

Design tailored specifically to YDS1's 18 clinical lessons across 4 chapters:
  - Strips empty `## NỘI DUNG` wrapper headings & standalone `[Hình ...]`/`[Sơ đồ ...]` lines.
  - Tracks major A./B./PHÁC ĐỒ sections explicitly (`pA:`, `pB:`, `pP:`) so repeating numbers
    (`1.`, `2.`, `Xử trí`) in C1_B01, C2_B05, C3_B04, C4_B03 never collide.
  - Converts ALL 15 Markdown tables (sterilization cycles, chemical disinfectants, ion concentrations,
    anesthetic potency/pKa/toxicity, vasoconstrictor max cartridges, Gell & Coombs allergy,
    pregnancy & lactation drug safety, diabetes type I/II protocols) into natural Vietnamese prose
    with 100% exact fidelity to numbers and drug names.
  - Sub-splits the 3 oversized single blocks (>1,050 E5 tokens) cleanly at verbatim natural transitions:
      * YDS1_C1_B02 1.       -> Dịch tễ học HBV | Dịch tễ học HIV/AIDS
      * YDS1_C3_B04 2.5.2.2  -> Dời chỗ chân răng hàm trên (xoang hàm, hố dưới thái dương) | Dời chỗ hàm dưới & dị vật đường thở/tiêu hóa
      * YDS1_C3_B04 3.1.3    -> Hỏi bệnh sử, 5 thuốc chữ A & bệnh toàn thân | Xét nghiệm PT/INR & vết bầm máu
  - Isolates EVERY major clinical entity (each anesthetic technique, each complication, each
    special-patient group: pregnancy, lactation, alcohol, cardiovascular, bleeding, infection,
    diabetes, radiation, chemotherapy).
  - Applies shared Gold-Standard text hygiene (mid-sentence page-break join + footnote cleaning).
  - Enforces strict contiguity, monotonic order, ZERO dropped blocks, ZERO pipe tables.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.rag.local_embeddings import LocalE5Embeddings
from parent_builder_utils import extract_and_clean_footnotes, finalize_parent_body, join_across_page_breaks

YDS1_DIR = REPO / "data/processed/internal_books_clean_md/YDS1"
OUT_DIR = REPO / "data/processed/internal_v4_staging/YDS1"

# Natural Vietnamese prose replacements for ALL 15 Markdown tables in YDS1
TABLE_PROSE_MAP: dict[str, list[tuple[str, str]]] = {
    "YDS1_C1_B01": [
        (
            r"(?m)^\| Nhiệt độ \| Thời gian khử trùng \|\n\|---\|---\|\n[\s\S]*?\| 138°C \(280°F\) \| 1 ½ phút \|",
            (
                "Hướng dẫn thời gian khử trùng dụng cụ theo nhiệt độ:\n"
                "- Hơi nóng khô (Poupinel):\n"
                "  + 121°C (250°F): 6–12 giờ.\n"
                "  + 140°C (285°F): 3 giờ.\n"
                "  + 150°C (300°F): 2 giờ 30 phút (2½ giờ).\n"
                "  + 160°C (320°F): 2 giờ.\n"
                "  + 170°C (340°F): 1 giờ.\n"
                "- Hơi nóng ướt (Autoclave):\n"
                "  + 116°C (240°F): 60 phút.\n"
                "  + 118°C (245°F): 36 phút.\n"
                "  + 121°C (250°F): 24 phút.\n"
                "  + 125°C (257°F): 16 phút.\n"
                "  + 132°C (270°F): 4 phút.\n"
                "  + 138°C (280°F): 1 phút 30 giây (1½ phút)."
            ),
        ),
        (
            r"(?m)^\| Dụng cụ \| Nhiệt độ \(°C\) \| Áp suất \(bar\*\) \|[^\n]+\n\|---\|---\|---\|---\|---\|---\|---\|\n[\s\S]*?\| Có gói \| \| 2,03 \| 8 \| 15 \| 35-44 \| 37-46 \|",
            (
                "Chu trình tiệt trùng dụng cụ theo đóng gói và nhiệt độ:\n"
                "- Dụng cụ không gói ở 121°C, áp suất 1,04 bar: thời gian hấp 20 phút, làm khô 10 phút, tổng chu kỳ hấp 40–49 phút (điện 230V) hoặc 51–52 phút (điện 115V).\n"
                "- Dụng cụ có gói ở 121°C, áp suất 1,04 bar: thời gian hấp 30 phút, làm khô 15 phút, tổng chu kỳ hấp 54–63 phút (điện 230V) hoặc 56–65 phút (điện 115V).\n"
                "- Dụng cụ không gói ở 134°C, áp suất 2,03 bar: thời gian hấp 4 phút, làm khô 10 phút, tổng chu kỳ hấp 26–35 phút (điện 230V) hoặc 28–37 phút (điện 115V).\n"
                "- Dụng cụ có gói ở 134°C, áp suất 2,03 bar: thời gian hấp 8 phút, làm khô 15 phút, tổng chu kỳ hấp 35–44 phút (điện 230V) hoặc 37–46 phút (điện 115V)."
            ),
        ),
        (
            r"(?m)^\| \| Tên thương mại \| Thời gian tẩy trùng \| Hiệu quả Trung bình \| Hiệu quả Cao \|\n\|---\|---\|---\|:---:\|:---:\|\n[\s\S]*?\| O-Phenylphenol 9%[^\n]+\|",
            (
                "Hiệu quả và thời gian khử trùng của các loại hóa chất:\n"
                "- Formaldehyde 3%, 8%, hoặc 8% trong alcohol 70%: thời gian tẩy trùng > 30 giây (hiệu quả trung bình) và 10 giờ (hiệu quả cao).\n"
                "- Glutaraldehyde 2% (tên thương mại Wavicide, Sterall): ở nhiệt độ phòng > 10 giây (hiệu quả trung bình); ở 40–45°C trong 4 giờ (hiệu quả cao); ở 60°C trong 1 giờ (hiệu quả cao).\n"
                "- Glutaraldehyde 2% kiềm với đệm phenol (tên thương mại Sorcidine): tỉ lệ 1:16 > 10 giây (hiệu quả trung bình); nguyên chất trong 7 giờ (hiệu quả cao).\n"
                "- Dung dịch kiềm Glutaraldehyde 2% (tên thương mại Cidex, Procide, Glutarex, Omnicide): ≥ 10 phút (hiệu quả trung bình); 10 giờ (hiệu quả cao).\n"
                "- Hợp chất Clo 1% tỉ lệ 1:5 (tên thương mại Clorox): ≥ 30 phút, hiệu quả trung bình.\n"
                "- Iodophor 1% Iodine (tên thương mại Betadine, Isodine): ≥ 30 phút, hiệu quả trung bình.\n"
                "- O-Phenylphenol 9% và O-benzyl-P-chlorophenol 1% tỉ lệ 1:32 (tên thương mại Omni II): ≥ 10 phút, hiệu quả trung bình."
            ),
        ),
    ],
    "YDS1_C2_B01": [
        (
            r"(?m)^\| Các loại ion \| K⁺ \| Na⁺ \| Cl⁻ \|\n\|---\|---\|---\|---\|\n[\s\S]*?\| Bên trong màng tế bào \| 140 \| 10 \| 4 \(mEq\) \|",
            (
                "So sánh nồng độ ion bên ngoài và bên trong màng tế bào (đơn vị mEq):\n"
                "- Bên ngoài màng tế bào: K+ là 5 mEq, Na+ là 142 mEq, Cl- là 101 mEq.\n"
                "- Bên trong màng tế bào: K+ là 140 mEq, Na+ là 10 mEq, Cl- là 4 mEq."
            ),
        ),
    ],
    "YDS1_C2_B03": [
        (
            r"(?m)^\| Thuốc tê \| Hiệu quả tê \| Thời gian bắt đầu tê \| Thời gian tác dụng \| Độc tính \|\n\|[\s:| -]+\|\n[\s\S]*?\| Articaine \| 1,5 \| 1 \| 3 \| 1,5 \|",
            (
                "So sánh hiệu quả tê, thời gian bắt đầu tê, thời gian tác dụng và độc tính của một số thuốc tê (lấy Procaine làm chuẩn = 1):\n"
                "- Procaine: hiệu quả tê 1; thời gian bắt đầu tê 1; thời gian tác dụng 1; độc tính 1.\n"
                "- Lidocaine: hiệu quả tê 4; thời gian bắt đầu tê 0,8; thời gian tác dụng 1,5; độc tính 2.\n"
                "- Mepivacaine: hiệu quả tê 2; thời gian bắt đầu tê 1; thời gian tác dụng 1,5; độc tính 2.\n"
                "- Prilocaine: hiệu quả tê 3; thời gian bắt đầu tê 1; thời gian tác dụng 1,5; độc tính 1,5.\n"
                "- Articaine: hiệu quả tê 1,5; thời gian bắt đầu tê 1; thời gian tác dụng 3; độc tính 1,5."
            ),
        ),
        (
            r"(?m)^\| Thuốc \| pKa \| % ion hóa \| % không ion hóa \| Thời gian bắt đầu tê \(phút\) \|\n\|[\s:| -]+\|\n[\s\S]*?\| Procaine \| 8,9 \| 97 \| 3 \| 14-18 \|",
            (
                "Liên hệ giữa pKa, tỉ lệ ion hóa và thời gian bắt đầu tê ở pH 7,4:\n"
                "- Mepivacaine: pKa 7,6; 67% ion hóa; 33% không ion hóa; bắt đầu tê sau 2–3 phút.\n"
                "- Lidocaine: pKa 7,8; 71% ion hóa; 29% không ion hóa; bắt đầu tê sau 2–4 phút.\n"
                "- Prilocaine: pKa 7,8; 71% ion hóa; 29% không ion hóa; bắt đầu tê sau 2–4 phút.\n"
                "- Articaine: pKa 7,8; 71% ion hóa; 29% không ion hóa; bắt đầu tê sau 2–4 phút.\n"
                "- Etidocaine: pKa 7,9; 76% ion hóa; 24% không ion hóa; bắt đầu tê sau 2–4 phút.\n"
                "- Bupivacaine: pKa 8,1; 83% ion hóa; 17% không ion hóa; bắt đầu tê sau 5–8 phút.\n"
                "- Propoxycaine: pKa 8,9; 97% ion hóa; 3% không ion hóa; bắt đầu tê sau 9–14 phút.\n"
                "- Procaine: pKa 8,9; 97% ion hóa; 3% không ion hóa; bắt đầu tê sau 14–18 phút."
            ),
        ),
        (
            r"(?m)^\| \*Biểu hiện lâm sàng\* \| \*Nồng độ trong máu \(µg/ml\)\* \|\n\|---\|---\|\n[\s\S]*?\| Cơn co giật rung \| >7\.5 \|",
            (
                "Liên hệ giữa nồng độ thuốc tê trong máu (µg/ml) và biểu hiện lâm sàng trên hệ thần kinh trung ương:\n"
                "- Chống co giật: 0,5–4 µg/ml.\n"
                "- Tiền cơn co giật: 4,5–7 µg/ml.\n"
                "- Cơn co giật rung: > 7,5 µg/ml."
            ),
        ),
        (
            r"(?m)^\| Triệu chứng khách quan \| Triệu chứng chủ quan \|\n\|---\|---\|\n[\s\S]*?\| \| Xáo trộn thính giác[^\n]+\|",
            (
                "Các triệu chứng tiền co giật do quá liều thuốc tê:\n"
                "- Triệu chứng khách quan: nói lắp; run rẩy; rung cơ, máy cơ mặt và các đầu chi.\n"
                "- Triệu chứng chủ quan: tê cứng lưỡi và vùng quanh miệng; cảm giác nóng, bứt rứt trên da; nhức đầu nhẹ; xáo trộn thị giác (hoa mắt, chóng mặt, không nhìn tập trung); xáo trộn thính giác (ù tai); mất định hướng; buồn ngủ, lơ mơ."
            ),
        ),
        (
            r"(?m)^\| \| Triệu chứng khách quan \| Triệu chứng chủ quan \|\n\|---\|---\|---\|\n[\s\S]*?\| Quá liều nặng \|[^\n]+\|",
            (
                "Tóm tắt triệu chứng khi quá liều thuốc tê:\n"
                "- Quá liều ở mức độ nhẹ và trung bình:\n"
                "  + Triệu chứng khách quan: lo sợ, hồi hộp, kích thích, nói nhiều, nói lắp, rung giật nhãn cầu, rung cơ (đặc biệt cơ mặt và đầu chi); tăng nhịp tim, tăng huyết áp, tăng hô hấp.\n"
                "  + Triệu chứng chủ quan: nhức đầu, nóng bừng đầu, hoa mắt, chóng mặt, tiếng ồn trong tai, cảm giác ớn lạnh, rùng mình, buồn ngủ, mất định hướng, mất tri giác; tê cứng lưỡi và vùng quanh miệng.\n"
                "- Quá liều nặng: cơn co giật toàn thể, tiếp sau là suy giảm toàn bộ thần kinh trung ương, giảm huyết áp, giảm nhịp tim và giảm hô hấp."
            ),
        ),
        (
            r"(?m)^\| Thuốc tê \| Liều dùng \(mg\) \| Nồng độ trong máu \(µg/ml\) \| Nồng độ trong máu \(µg/ml\) \|\n\|[\s:| -]+\|\n[\s\S]*?\| Etidocaine \| 300 \| 1,4 \| 1,3 \|",
            (
                "Nồng độ thuốc tê trong máu (µg/ml) khi không có và khi có thuốc co mạch Epinephrine 1/200.000:\n"
                "- Mepivacaine (liều 500 mg): không thuốc co mạch đạt 4,7 µg/ml; có thuốc co mạch đạt 3 µg/ml.\n"
                "- Lidocaine (liều 400 mg): không thuốc co mạch đạt 4,3 µg/ml; có thuốc co mạch đạt 3 µg/ml.\n"
                "- Prilocaine (liều 200 mg): không thuốc co mạch đạt 2,8 µg/ml; có thuốc co mạch đạt 2,6 µg/ml.\n"
                "- Etidocaine (liều 300 mg): không thuốc co mạch đạt 1,4 µg/ml; có thuốc co mạch đạt 1,3 µg/ml."
            ),
        ),
    ],
    "YDS1_C3_B04": [
        (
            r"(?m)^\| \| Chích nhanh vào máu \| Tổng liều quá lớn \| Hấp thu nhanh \| Chuyển hóa chậm \| Thải trừ chậm \|\n\|---\|---\|---\|---\|---\|---\|\n[\s\S]*?\| Nhóm thuốc tê \|[^\n]+\|",
            (
                "So sánh 5 dạng phản ứng quá liều thuốc tê:\n"
                "- Chích nhanh vào máu: xảy ra thường xuyên; xuất hiện nhanh nhất (vài giây, chích vào động mạch biểu hiện nhanh hơn tĩnh mạch); cường độ mạnh nhất; kéo dài 2–3 phút; dự phòng chính là rút ngược piston và chích chậm; gặp ở cả nhóm Amide và Ester.\n"
                "- Tổng liều quá lớn: rất dễ xảy ra; xuất hiện sau 3–5 phút; cường độ bắt đầu từ từ rồi tăng dần sang trầm trọng; kéo dài 5–30 phút tùy liều và khả năng chuyển hóa thải trừ; dự phòng chính là dùng liều tối thiểu; gặp ở nhóm Amide (Ester ít hơn).\n"
                "- Hấp thu nhanh: khả năng xảy ra gần giống liều bình thường cao nếu không dùng thuốc co mạch; xuất hiện sau 3–5 phút; cường độ tăng dần sang trầm trọng; kéo dài 5–30 phút; dự phòng chính là dùng thuốc co mạch, hạn chế dùng thuốc tê thoa hoặc dùng loại không hấp thu (base); gặp chủ yếu nhóm Amide.\n"
                "- Chuyển hóa chậm: không thường xuyên; xuất hiện sau 10–30 phút; cường độ tăng chậm; thời gian tiềm tàng kéo dài nhất; dự phòng chính là đánh giá khả năng đáp ứng trước điều trị của bệnh nhân; gặp ở cả Amide và Ester.\n"
                "- Thải trừ chậm: rất ít khi xảy ra; xuất hiện từ 10 phút đến vài giờ; cường độ tăng chậm; thời gian tồn tại kéo dài nhất vì không chuyển hóa và thải trừ được; dự phòng bằng đánh giá bệnh nhân trước điều trị; gặp ở cả Amide và Ester."
            ),
        ),
        (
            r"(?m)^\| Nồng độ \| Loại thuốc \| Mg/ml \| Mg/1,8ml \| Số lượng ống thuốc tê tối đa cho bệnh nhân \| \|\n\|[\s:| -]+\|\n[\s\S]*?\| 1:200 000 \| Epinephrine \| 0,005 \| 0,009 \| 20 \| 4 \|",
            (
                "Nồng độ thuốc co mạch và số ống thuốc tê (1,8 ml) tối đa dùng trong nha khoa:\n"
                "- Epinephrine 1:1.000 (bộ cấp cứu): 1,0 mg/ml — không dùng để gây tê nha khoa.\n"
                "- Epinephrine 1:10.000 (bộ cấp cứu): 0,1 mg/ml — không dùng để gây tê nha khoa.\n"
                "- Levonordefrin 1:20.000: 0,5 mg/ml (0,09 mg/ống 1,8 ml); tối đa 10 ống ở người khỏe mạnh, tối đa 2 ống ở bệnh nhân tim mạch.\n"
                "- Levarterenol 1:30.000: 0,034 mg/ml (0,06 mg/ống 1,8 ml); tối đa 5 ống ở người khỏe mạnh, tối đa 2 ống ở bệnh nhân tim mạch.\n"
                "- Epinephrine 1:50.000: 0,02 mg/ml (0,036 mg/ống 1,8 ml); tối đa 5 ống ở người khỏe mạnh, tối đa 1 ống ở bệnh nhân tim mạch.\n"
                "- Epinephrine 1:100.000: 0,01 mg/ml (0,018 mg/ống 1,8 ml); tối đa 10 ống ở người khỏe mạnh, tối đa 2 ống ở bệnh nhân tim mạch.\n"
                "- Epinephrine 1:200.000: 0,005 mg/ml (0,009 mg/ống 1,8 ml); tối đa 20 ống ở người khỏe mạnh, tối đa 4 ống ở bệnh nhân tim mạch."
            ),
        ),
        (
            r"(?m)^\| Loại \| Cơ chế \| KT chủ yếu \| Thời gian phản ứng \| Biểu hiện lâm sàng \|\n\|[\s:| -]+\|\n[\s\S]*?\| IV \| Phản ứng muộn \|[^\n]+\|",
            (
                "Phân loại 4 típ phản ứng dị ứng theo Gell và Coombs:\n"
                "- Loại I (Phản vệ): kháng thể chủ yếu IgE; xuất hiện sau vài giây đến vài phút; biểu hiện gồm phản ứng phản vệ do thuốc hay côn trùng đốt, suyễn dị ứng, viêm mũi dị ứng, phù, sốt.\n"
                "- Loại II (Độc tính tế bào): kháng thể IgG, IgM (hoạt hóa bổ thể); xuất hiện sau vài giây đến vài phút; biểu hiện gồm phản ứng truyền máu, tán huyết tự miễn, thiếu máu tán huyết.\n"
                "- Loại III (Phức hợp miễn dịch): kháng thể IgG; xuất hiện sau 6–8 giờ; biểu hiện gồm viêm ổ răng dị ứng, viêm gan virus cấp tính.\n"
                "- Loại IV (Phản ứng muộn): qua trung gian tế bào (bảng gốc ghi IgG); xuất hiện sau 48 giờ; biểu hiện gồm viêm da tiếp xúc, phản ứng thải trừ mảnh ghép, viêm gan mạn tính."
            ),
        ),
        (
            r"(?m)^\| Thành phần \| Vai trò \|\n\|[\s:| -]+\|\n[\s\S]*?\| Nước cất \| Dung dịch hòa tan \|",
            (
                "Các thành phần trong một ống thuốc tê chích và vai trò:\n"
                "- Thuốc tê: ngăn chặn dẫn truyền thần kinh.\n"
                "- Thuốc co mạch: giảm hấp thu thuốc tê vào máu, làm tăng thời gian tác động và giảm độc tính của thuốc tê.\n"
                "- Sodium metabisulfite: chất chống oxy hóa cho thuốc co mạch.\n"
                "- Methylparaben: chất bảo quản giúp tăng thời gian sử dụng và ức chế vi khuẩn.\n"
                "- Sodium chloride: đóng vai trò chất đệm đẳng trương.\n"
                "- Nước cất: dung dịch hòa tan."
            ),
        ),
    ],
    "YDS1_C4_B01": [
        (
            r"(?m)^\| Aspirin và NSAIDs[^\n]+\|\n\| :--- \|",
            (
                "Các thuốc không được sử dụng trong thai kỳ:\n"
                "- Aspirin và các thuốc kháng viêm không steroid (NSAIDs)\n"
                "- Carbamazepine\n"
                "- Chlordiazepoxide\n"
                "- Corticosteroid\n"
                "- Diazepam và các thuốc nhóm Benzodiazepine\n"
                "- Morphine\n"
                "- Phenobarbital\n"
                "- Promethazine hydrochloride\n"
                "- Propoxyphene\n"
                "- Tetracycline"
            ),
        ),
        (
            r"(?m)^\| Không gây biểu hiện lâm sàng cho trẻ bú sữa mẹ \| Có khả năng gây biểu hiện lâm sàng cho trẻ bú sữa mẹ \|\n\| :--- \| :--- \|\n[\s\S]*?\| Meperidine \| Tetracycline \|",
            (
                "Tác động của một số thuốc qua sữa mẹ đối với trẻ đang bú:\n"
                "- Nhóm thuốc không gây biểu hiện lâm sàng cho trẻ bú sữa mẹ: Acetaminophen, Antihistamine, Cephalexin, Codeine, Erythromycine, Fluoride, Lidocaine, Oxacilline, Meperidine.\n"
                "- Nhóm thuốc có khả năng gây biểu hiện lâm sàng cho trẻ bú sữa mẹ: Ampicilline, Aspirin, Atropine, Barbiturates, Corticosteroids, Diazepam, Metronidazole, Penicilline, Tetracycline."
            ),
        ),
    ],
    "YDS1_C4_B06": [
        (
            r"(?m)^\| Loại I \| Loại II \|\n\|---\|---\|\n[\s\S]*?\| Điều trị phòng ngừa nhiễm trùng \| Điều trị phòng ngừa nhiễm trùng \|",
            (
                "Tóm tắt các bước xử trí nhổ răng đối với bệnh nhân đái tháo đường loại I và loại II:\n"
                "- Nguyên tắc chung cho cả hai loại I và II:\n"
                "  + Hoãn can thiệp đến khi đường huyết ổn định, tham khảo ý kiến bác sĩ chuyên khoa nội tiết.\n"
                "  + Can thiệp vào buổi sáng sớm, tránh thời gian can thiệp kéo dài.\n"
                "  + Theo dõi các dấu hiệu sinh tồn trước, trong và sau can thiệp; theo dõi tri giác liên tục khi can thiệp.\n"
                "  + Theo dõi kỹ các dấu hiệu hạ đường huyết và điều trị phòng ngừa nhiễm trùng.\n"
                "- Riêng bệnh nhân đái tháo đường loại I: hội chẩn với bác sĩ chuyên khoa để điều chỉnh liều insulin phù hợp sau phẫu thuật do bệnh nhân bị hạn chế ăn uống.\n"
                "- Riêng bệnh nhân đái tháo đường loại II: không dùng thuốc hạ đường huyết trong ngày nếu bệnh nhân không ăn được trước và sau phẫu thuật; chỉ dùng thuốc khi bệnh nhân ăn uống bình thường ngay trong ngày phẫu thuật."
            ),
        ),
    ],
}

# Verbatim sub-splits for the 3 oversized (>1,050 E5 tokens) single blocks in YDS1
SUBSPLIT_RULES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("YDS1_C1_B02", "s0:1"): (r"^Nhiễm HIV đến nay là vấn đề của toàn cầu\.", "s0:1a", "s0:1b"),
    ("YDS1_C3_B04", "sB:2.5.2.2"): (r"^Khi nhổ các chân răng hàm dưới bằng các áp lực quá mạnh", "sB:2.5.2.2a", "sB:2.5.2.2b"),
    ("YDS1_C3_B04", "sB:3.1.3"): (r"^Bệnh nhân có bệnh lý về đông máu cần được xét nghiệm máu trước phẫu thuật", "sB:3.1.3a", "sB:3.1.3b"),
}


def clean_inline_latex(text: str) -> str:
    repls = [
        (r"$\text{V}_1$", "V1"), (r"$\text{V}_2$", "V2"), (r"$\text{V}_3$", "V3"),
        (r"$V_1$", "V1"), (r"$V_2$", "V2"), (r"$V_3$", "V3"),
        (r"$0,5\text{-}2\mu\text{g/ml}$", "0,5–2 µg/ml"),
        (r"$1\mu\text{g/ml}$", "1 µg/ml"),
        (r"$\mu\text{g/ml}$", "µg/ml"),
        (r"$45^\circ$", "45°"),
        (r"$10-15$", "10–15"),
        (r"$\alpha 1$", "α1"), (r"$\alpha 2$", "α2"), (r"$\beta 1$", "β1"),
        (r"$\alpha$", "α"), (r"$\beta$", "β"), (r"$\gamma$", "γ"), (r"$\mu$", "µ"),
        (r"$\rightarrow$", "→"), (r"$\uparrow$", "↑"), (r"$\approx$", "≈"),
        (r"$10^3$", "10³"), (r"$10^5$", "10⁵"), (r"$10^7$", "10⁷"),
        (r"$^3$", "³"),
        (r"$^0$C", "°C"), (r"$\ge$", "≥"), (r"$\le$", "≤"), (r"$\pm$", "±"),
    ]
    for a, b in repls:
        text = text.replace(a, b)
    return text


def detect_major_section(clean_title: str) -> str | None:
    if re.match(r"^A\.\s+", clean_title):
        return "sA"
    if re.match(r"^B\.\s+", clean_title):
        return "sB"
    if clean_title.startswith("PHÁC ĐỒ THUỐC CẤP CỨU"):
        return "sP"
    return None


def normalize_key(clean_title: str) -> str:
    t = re.sub(r"^[*_]+", "", clean_title).strip()
    # Check numbered prefixes (1., 2.1.3, 4.3.1.2, a., b.)
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", t)
    if m:
        return m.group(1)
    m2 = re.match(r"^([ab])\.\s+", t)
    if m2:
        return m2.group(1)
    return t[:28]


def parse_yds1_blocks(lesson_id: str, md_text: str) -> list[dict[str, Any]]:
    raw_blocks: list[dict[str, Any]] = []
    cur_page = None
    cur_sec = "s0"
    cur: dict[str, Any] | None = None
    seen_keys: dict[str, int] = {}

    for ln in md_text.splitlines():
        s = ln.strip()
        pm = re.match(r"^<!-- PDF_PAGE: (\d+) -->$", s)
        if pm:
            cur_page = int(pm.group(1))
            if cur is not None:
                cur["lines"].append(ln)
            continue
        hm = re.match(r"^(#{1,5})\s+(.+)$", s)
        if hm:
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            clean_title = re.sub(r"^[*_]+(.*?)[*_]+$", r"\1", title).strip()
            # Drop empty `NỘI DUNG` wrapper (unless it has direct body text like C2_B04)
            if lvl == 1:
                cur = {"key": f"{cur_sec}:ROOT", "lvl": 1, "heading": clean_title, "lines": [], "pages": {cur_page} if cur_page else set()}
                raw_blocks.append(cur)
                continue
            maj = detect_major_section(clean_title)
            if maj and not (lesson_id == "YDS1_C4_B03" and maj in {"sA", "sB"}):
                cur_sec = maj
                cur = {"key": f"{cur_sec}:HEAD", "lvl": lvl, "heading": clean_title, "lines": [], "pages": {cur_page} if cur_page else set()}
                raw_blocks.append(cur)
                continue
            k = normalize_key(clean_title)
            full_k = f"{cur_sec}:{k}"
            # Disambiguate rare duplicate unnumbered subheadings like two `Xử trí` under `2.1.2` & `2.1.3` in C3_B04
            cnt = seen_keys.get(full_k, 0) + 1
            seen_keys[full_k] = cnt
            if cnt > 1 and not re.match(r"^\d", k):
                full_k = f"{full_k}#{cnt}"
            cur = {"key": full_k, "lvl": lvl, "heading": clean_title, "lines": [], "pages": {cur_page} if cur_page else set()}
            raw_blocks.append(cur)
        else:
            if cur is not None:
                if s and cur_page:
                    cur["pages"].add(cur_page)
                cur["lines"].append(ln)

    # Apply verbatim sub-splits + footnote extraction + page-break joining
    blocks: list[dict[str, Any]] = []
    for blk in raw_blocks:
        rule = SUBSPLIT_RULES.get((lesson_id, blk["key"]))
        if rule:
            marker_rx, key_a, key_b = rule
            split_idx = None
            for idx, ln in enumerate(blk["lines"]):
                if re.match(marker_rx, ln.strip()):
                    split_idx = idx
                    break
            if split_idx is None:
                raise ValueError(f"{lesson_id} {blk['key']}: sub-split marker not found: {marker_rx}")
            init_p = min(blk["pages"]) if blk["pages"] else None
            raw_a, notes_a = extract_and_clean_footnotes("\n".join(blk["lines"][:split_idx]))
            raw_b, notes_b = extract_and_clean_footnotes("\n".join(blk["lines"][split_idx:]))
            lines_a, pages_a = join_across_page_breaks(raw_a.splitlines())
            lines_b, pages_b = join_across_page_breaks(raw_b.splitlines())
            if init_p and not pages_a:
                pages_a.add(init_p)
            if not pages_b and pages_a:
                pages_b.add(max(pages_a))
            elif init_p and not pages_b:
                pages_b.add(init_p)
            blocks.append({"key": key_a, "lvl": blk["lvl"], "heading": blk["heading"], "lines": lines_a, "pages": pages_a, "notes": notes_a})
            blocks.append({"key": key_b, "lvl": blk["lvl"], "heading": "", "lines": lines_b, "pages": pages_b, "notes": notes_b})
        else:
            cleaned_raw, notes = extract_and_clean_footnotes("\n".join(blk["lines"]))
            joined_lines, extra_pages = join_across_page_breaks(cleaned_raw.splitlines())
            blk["lines"] = joined_lines
            blk["pages"].update(extra_pages)
            blk["notes"] = notes
            blocks.append(blk)
    return blocks


# Hand-crafted Parent Plan for ALL 18 lessons of YDS1 (Phẫu thuật miệng Tập 1)
YDS1_PARENT_PLAN: dict[str, list[tuple[str, list[str]]]] = {
    "YDS1_C1_B01": [
        ("Chương 1, Bài 1: Lịch sử vô trùng và các yếu tố nguy cơ nhiễm trùng trong phẫu thuật răng miệng", ["s0:LỊCH SỬ", "s0:YẾU TỐ NGUY CƠ NHIỄM TRÙNG", "s0:Nguồn lây nhiễm", "s0:Yếu tố toàn thân"]),
        ("Chương 1, Bài 1: Yêu cầu vô trùng về thiết kế, thiết bị, ánh sáng và tẩy trùng phòng mổ răng miệng", ["sA:HEAD", "sA:1"]),
        ("Chương 1, Bài 1: Khử nhiễm và các phương pháp vô trùng dụng cụ phẫu thuật răng miệng", ["sA:2_own", "sA:2.1", "sA:2.2_own", "sA:2.2.1", "sA:2.2.2_own"]),
        ("Chương 1, Bài 1: Tiệt trùng nóng bằng hơi nóng khô Poupinel và hơi nóng ướt Autoclave", ["sA:2.2.2.1", "sA:a", "sA:b"]),
        ("Chương 1, Bài 1: Bảng hướng dẫn nhiệt độ, chu trình hấp tiệt trùng và tiệt trùng bằng khí", ["sA:Bảng 1-1. Hướng dẫn tiệt trù", "sA:Bảng 1-2. Chu trình tiệt trù", "sA:2.2.2.2"]),
        ("Chương 1, Bài 1: Khử trùng dụng cụ nha khoa bằng hóa chất và thời gian, hiệu quả từng loại", ["sA:2.2.2.3", "sA:Bảng 1-3. Hiệu quả và thời g"]),
        ("Chương 1, Bài 1: Phương tiện và kỹ thuật rửa tay phẫu thuật trong quy trình vô trùng đối với toán mổ", ["sA:3_own", "sA:3.1"]),
        ("Chương 1, Bài 1: Kỹ thuật mặc áo mổ, mang găng tay và tháo bỏ găng vô trùng", ["sA:3.2", "sA:3.3", "sA:3.4"]),
        ("Chương 1, Bài 1: Vô trùng đối với bệnh nhân và tóm tắt các nguyên tắc tổng quát của kỹ thuật vô trùng trong phẫu thuật miệng", ["sA:4"]),
        ("Chương 1, Bài 1: Yêu cầu vô trùng đối với phòng nhổ răng, dụng cụ, bác sĩ, trợ thủ và bệnh nhân trong nhổ răng", ["sB:HEAD", "sB:1", "sB:2", "sB:3"]),
    ],
    "YDS1_C1_B02": [
        ("Chương 1, Bài 2: Dịch tễ học bệnh viêm gan siêu vi B (HBV) trên thế giới và tại Việt Nam", ["s0:1a"]),
        ("Chương 1, Bài 2: Dịch tễ học nhiễm HIV hoặc AIDS trên thế giới và tại Việt Nam", ["s0:1b"]),
        ("Chương 1, Bài 2: Đường lây truyền viêm gan siêu vi B qua máu, dịch tiết và quan hệ tình dục", ["s0:2_own", "s0:2.1_own", "s0:2.1.1", "s0:2.1.2"]),
        ("Chương 1, Bài 2: Đường lây truyền viêm gan siêu vi B ở trẻ em", ["s0:2.1.3"]),
        ("Chương 1, Bài 2: Đường lây nhiễm chu sinh và các kháng nguyên HBsAg, HBcAg, HBeAg của viêm gan siêu vi B", ["s0:2.1.4"]),
        ("Chương 1, Bài 2: Các đường lây truyền HIV qua tình dục, đường máu, từ mẹ sang con và những đường ít gặp", ["s0:2.2"]),
        ("Chương 1, Bài 2: Nguy cơ lây truyền HIV và HBV cho nhân viên y tế qua máu, nước bọt và bề mặt môi trường", ["s0:2.3"]),
        ("Chương 1, Bài 2: Các biện pháp phòng tránh lây nhiễm HIV và HBV cho bệnh nhân và nhân viên nha khoa", ["s0:3"]),
    ],
    "YDS1_C2_B01": [
        ("Chương 2, Bài 1: Định nghĩa, phân loại đau, ngưỡng đau, phản ứng đau và cơ chế nhận biết đau", ["s0:1"]),
        ("Chương 2, Bài 1: Ba chặng của đường dẫn truyền cảm giác đau vùng răng miệng", ["s0:2"]),
        ("Chương 2, Bài 1: Cơ chế dẫn truyền xung đau qua sợi thần kinh và qua xináp", ["s0:3"]),
        ("Chương 2, Bài 1: Các phương pháp chế ngự đau trong nha khoa bằng loại bỏ nguyên nhân, chặn dẫn truyền và nâng ngưỡng đau", ["s0:4_own", "s0:4.1", "s0:4.2", "s0:4.3_own"]),
        ("Chương 2, Bài 1: Phân loại và đặc điểm các thuốc giảm đau ngoại biên gồm nhóm hạ sốt, kháng viêm NSAIDs và giảm đau thuần túy", ["s0:4.3.1"]),
        ("Chương 2, Bài 1: Thuốc giảm đau trung ương, phương pháp ức chế vỏ não và tâm lý liệu pháp trong kiểm soát đau", ["s0:4.3.2", "s0:4.4", "s0:4.5"]),
    ],
    "YDS1_C2_B02": [
        ("Chương 2, Bài 2: Đại cương, nguyên ủy và chức năng sinh lý của dây thần kinh V gồm các nhánh V1, V2 và V3", ["s0:1"]),
        ("Chương 2, Bài 2: Giải phẫu dây thần kinh mắt (V1) và các nhánh bên, nhánh tận, nhánh nối", ["s0:2"]),
        ("Chương 2, Bài 2: Giải phẫu dây thần kinh hàm trên (V2) và các nhánh bên, nhánh tận, nhánh nối", ["s0:3"]),
        ("Chương 2, Bài 2: Giải phẫu dây thần kinh hàm dưới (V3) và các nhánh bên, thân trước, thân sau", ["s0:4_own", "s0:4.1", "s0:4.2"]),
        ("Chương 2, Bài 2: Các nhánh nối của dây thần kinh hàm dưới (V3)", ["s0:4.4"]),
    ],
    "YDS1_C2_B03": [
        ("Chương 2, Bài 3: Đại cương, lịch sử phát triển và cấu trúc hóa học của thuốc tê trong nha khoa", ["s0:1_own", "s0:1.1", "s0:Lịch sử của thuốc tê và ứng ", "s0:1.2"]),
        ("Chương 2, Bài 3: Phân loại và cơ chế tác động của thuốc tê", ["s0:1.3", "s0:1.4"]),
        ("Chương 2, Bài 3: Ảnh hưởng của các đặc tính lý hóa cơ bản như pKa, hiệu quả tê và độ tan đến tác động của thuốc tê", ["s0:1.5_own", "s0:1.5.1"]),
        ("Chương 2, Bài 3: Các yếu tố ảnh hưởng đến hiệu quả gây tê gồm liều lượng, pH mô, cấu trúc sợi thần kinh, nơi chích và kỹ thuật", ["s0:1.5.2", "s0:1.5.3", "s0:1.5.4", "s0:1.5.5", "s0:1.5.6"]),
        ("Chương 2, Bài 3: Tác động toàn thân của thuốc tê lên hệ thần kinh trung ương và giai đoạn tiền co giật", ["s0:1.6_own", "s0:1.6.1", "s0:Triệu chứng tiền co giật"]),
        ("Chương 2, Bài 3: Giai đoạn co giật, giảm đau và hưng phấn khi quá liều thuốc tê trên thần kinh trung ương", ["s0:Giai đoạn co giật", "s0:Giảm đau", "s0:Hưng phấn"]),
        ("Chương 2, Bài 3: Tác động toàn thân của thuốc tê lên cơ tim và mạch máu ngoại biên của hệ tim mạch", ["s0:1.6.2", "s0:Tác động trực tiếp lên cơ ti", "s0:Tác động trực tiếp lên mạch "]),
        ("Chương 2, Bài 3: Độc tính tại chỗ trên mô, tác động lên hệ hô hấp và các tác động khác của thuốc tê", ["s0:1.6.3", "s0:1.6.4", "s0:1.6.5"]),
        ("Chương 2, Bài 3: Tính chất của thuốc tê lý tưởng, thuốc tê chích và quá trình chuyển hóa, thải trừ", ["s0:1.7", "s0:1.8"]),
        ("Chương 2, Bài 3: Một số thuốc tê chích thông dụng gồm Procaine, Propoxycaine, Lidocaine và Mepivacaine", ["s0:1.9_own", "s0:1.9.1", "s0:1.9.2", "s0:1.9.3", "s0:1.9.4"]),
        ("Chương 2, Bài 3: Đặc điểm và cách chọn lựa một số thuốc tê chích khác như Articaine, Prilocaine, Bupivacaine, Etidocaine và thuốc tê bề mặt", ["s0:1.9.5", "s0:1.9.6", "s0:1.9.7", "s0:1.9.8", "s0:1.9.9", "s0:1.9.10"]),
        ("Chương 2, Bài 3: Các thành phần trong dung dịch thuốc tê và vai trò, phân loại, cơ chế của thuốc co mạch", ["s0:2_own", "s0:2.1_own", "s0:2.1.1", "s0:2.1.2", "s0:2.1.3"]),
        ("Chương 2, Bài 3: Các thuốc co mạch điển hình gồm Epinephrine, Norepinephrine, Levonordefrine và Phenylephrine", ["s0:2.1.4"]),
        ("Chương 2, Bài 3: Nguyên tắc chọn lựa thuốc co mạch và vai trò của chất bảo quản trong ống thuốc tê", ["s0:2.1.5", "s0:2.2"]),
    ],
    "YDS1_C2_B04": [
        ("Chương 2, Bài 4: Đại cương gây tê tại chỗ và kỹ thuật gây tê bề mặt bằng phương pháp tạo lạnh, thoa và phun", ["s0:NỘI DUNG", "s0:1"]),
        ("Chương 2, Bài 4: Đại cương gây tê chích tại chỗ và kỹ thuật gây tê dưới niêm mạc", ["s0:2_own", "s0:2.1"]),
        ("Chương 2, Bài 4: Chỉ định, chống chỉ định, kỹ thuật, ưu khuyết điểm và biến chứng của gây tê cận chóp hay gây tê trên màng xương", ["s0:2.2"]),
        ("Chương 2, Bài 4: Chỉ định, chống chỉ định, kỹ thuật, ưu khuyết điểm và biến chứng của gây tê dây chằng", ["s0:2.3"]),
        ("Chương 2, Bài 4: Chỉ định, chống chỉ định, kỹ thuật, ưu khuyết điểm và biến chứng của gây tê vách giữa răng", ["s0:2.4"]),
        ("Chương 2, Bài 4: Chỉ định, chống chỉ định, kỹ thuật, ưu khuyết điểm và biến chứng của gây tê tủy răng", ["s0:2.5"]),
    ],
    "YDS1_C2_B05": [
        ("Chương 2, Bài 5: Mở đầu gây tê vùng và chỉ định, chống chỉ định, vùng tê của gây tê vùng dây thần kinh hàm trên", ["s0:MỞ ĐẦU", "sA:HEAD", "sA:1_own", "sA:1.1", "sA:1.2", "sA:1.3"]),
        ("Chương 2, Bài 5: Kỹ thuật trong miệng gây tê vùng dây thần kinh hàm trên", ["sA:1.4_own", "sA:1.4.1"]),
        ("Chương 2, Bài 5: Kỹ thuật ngoài miệng, ưu khuyết điểm, thất bại và biến chứng khi gây tê vùng dây thần kinh hàm trên", ["sA:1.4.2", "sA:1.5", "sA:1.6", "sA:1.7"]),
        ("Chương 2, Bài 5: Kỹ thuật gây tê dây thần kinh xương ổ trên sau hay thần kinh răng trên sau", ["sA:2"]),
        ("Chương 2, Bài 5: Kỹ thuật gây tê dây thần kinh xương ổ trên giữa hay thần kinh răng trên giữa", ["sA:3"]),
        ("Chương 2, Bài 5: Giải phẫu liên quan, chỉ định, chống chỉ định và vùng tê của gây tê lỗ dưới ổ mắt cho dây thần kinh xương ổ trên trước", ["sA:4_own", "sA:4.1", "sA:4.2", "sA:4.3"]),
        ("Chương 2, Bài 5: Kỹ thuật trong miệng gây tê dây thần kinh xương ổ trên trước tại lỗ dưới ổ mắt", ["sA:4.4_own", "sA:4.4.1"]),
        ("Chương 2, Bài 5: Kỹ thuật ngoài miệng, ưu khuyết điểm, thất bại và biến chứng khi gây tê lỗ dưới ổ mắt", ["sA:4.4.2", "sA:4.5", "sA:4.6", "sA:4.7"]),
        ("Chương 2, Bài 5: Chỉ định, vùng tê và kỹ thuật gây tê dây thần kinh mũi khẩu cái tại lỗ răng cửa", ["sA:5"]),
        ("Chương 2, Bài 5: Kỹ thuật gây tê dây thần kinh khẩu cái lớn tại lỗ khẩu cái sau", ["sA:6"]),
        ("Chương 2, Bài 5: Đại cương gây tê vùng hàm dưới và kỹ thuật Gow-Gates", ["sB:HEAD", "sB:1_own", "sB:1.1", "sB:1.2", "sB:1.3", "sB:1.4_own", "sB:1.4.1"]),
        ("Chương 2, Bài 5: Kỹ thuật Vazirani-Akinosi và kỹ thuật ngoài mặt gây tê vùng dây thần kinh hàm dưới", ["sB:1.4.2", "sB:1.4.3"]),
        ("Chương 2, Bài 5: Chỉ định, vùng tê và kỹ thuật gián tiếp gây tê dây thần kinh xương ổ dưới hay răng dưới", ["sB:2_own", "sB:2.1", "sB:2.2", "sB:2.3", "sB:2.4_own", "sB:2.4.1"]),
        ("Chương 2, Bài 5: Kỹ thuật trực tiếp, ưu khuyết điểm, thất bại và biến chứng khi gây tê dây thần kinh xương ổ dưới", ["sB:2.4.2", "sB:2.5", "sB:2.6", "sB:2.7"]),
        ("Chương 2, Bài 5: Kỹ thuật gây tê dây thần kinh lưỡi và dây thần kinh miệng", ["sB:3", "sB:4"]),
        ("Chương 2, Bài 5: Kỹ thuật gây tê dây thần kinh cằm và dây thần kinh răng cửa hàm dưới tại lỗ cằm", ["sB:5"]),
    ],
    "YDS1_C3_B01": [
        ("Chương 3, Bài 1: Mở đầu và các chỉ định nhổ răng liên quan đến tình trạng răng, phục hình, chỉnh hình và bệnh toàn thân", ["s0:1", "s0:2"]),
        ("Chương 3, Bài 1: Các chống chỉ định nhổ răng tạm thời tại chỗ hoặc toàn thân và chống chỉ định nhổ răng vĩnh viễn", ["s0:3"]),
    ],
    "YDS1_C3_B02": [
        ("Chương 3, Bài 2: Mở đầu và mục đích khám bệnh nhân trước khi nhổ răng thông thường", ["s0:1", "s0:2_own", "s0:2.1"]),
        ("Chương 3, Bài 2: Khám thân răng và chân răng trước khi nhổ răng thông thường", ["s0:2.2_own", "s0:2.2.1", "s0:2.2.2"]),
        ("Chương 3, Bài 2: Khám mô mềm chung quanh, các răng lân cận và mô xương trước khi nhổ răng", ["s0:2.2.3", "s0:2.2.4", "s0:2.2.5"]),
        ("Chương 3, Bài 2: Cấu tạo, phân loại kềm nhổ răng và cách cầm kềm", ["s0:3_own", "s0:3.1", "s0:❖ Cách cầm kềm:"]),
        ("Chương 3, Bài 2: Cấu tạo, phân loại nạy nhổ răng và các nguyên tắc cơ học khi nhổ răng", ["s0:3.2", "s0:3.3"]),
        ("Chương 3, Bài 2: Tư thế bệnh nhân, tư thế bác sĩ và tư thế bàn tay trái khi nhổ răng bằng kềm", ["s0:4_own", "s0:4.1", "s0:4.2", "s0:4.3"]),
        ("Chương 3, Bài 2: Sáu giai đoạn của quá trình nhổ răng bằng kềm", ["s0:4.4"]),
        ("Chương 3, Bài 2: Kỹ thuật nhổ răng bằng kềm ở các nhóm răng cửa, răng nanh, răng cối nhỏ, răng cối lớn và răng khôn hàm trên", ["s0:4.5_own", "s0:4.5.1"]),
        ("Chương 3, Bài 2: Kỹ thuật nhổ răng bằng kềm ở các nhóm răng cửa, răng nanh, răng cối nhỏ và răng cối lớn hàm dưới", ["s0:4.5.2"]),
        ("Chương 3, Bài 2: Kỹ thuật nhổ chân răng bằng kềm và tư thế khi nhổ chân răng bằng nạy", ["s0:5_own", "s0:5.1", "s0:5.2_own", "s0:5.2.1", "s0:5.2.2"]),
        ("Chương 3, Bài 2: Kỹ thuật sử dụng các loại nạy trong nhổ răng và nhổ chân răng", ["s0:5.2.3"]),
    ],
    "YDS1_C3_B03": [
        ("Chương 3, Bài 3: Đại cương quá trình lành thương, lành thương nguyên phát và thứ phát", ["s0:1_own", "s0:1.1", "s0:1.2"]),
        ("Chương 3, Bài 3: Ba giai đoạn lành thương ổ răng sau nhổ gồm hình thành cục máu đông, tổ chức mô liên kết mạch máu và hóa xương", ["s0:1.3"]),
        ("Chương 3, Bài 3: Chăm sóc ổ răng và cầm máu liền ngay sau nhổ răng", ["s0:2"]),
        ("Chương 3, Bài 3: Lời dặn và hướng dẫn chăm sóc bệnh nhân sau nhổ răng", ["s0:3"]),
    ],
    "YDS1_C3_B04": [
        ("Chương 3, Bài 4: Đại cương biến chứng toàn thân của gây tê trong nha khoa", ["sA:HEAD", "sA:1_own"]),
        ("Chương 3, Bài 4: Đại cương phản ứng quá liều thuốc tê và yếu tố thuận lợi do bệnh nhân", ["sA:1.1_own", "sA:1.1.1_own"]),
        ("Chương 3, Bài 4: Yếu tố thuốc tê gây quá liều thuốc tê", ["sA:1.1.1.2"]),
        ("Chương 3, Bài 4: Nguyên nhân gây quá liều thuốc tê do chuyển hóa, tổng liều quá lớn, hấp thu nhanh và chích trúng mạch máu", ["sA:1.1.2"]),
        ("Chương 3, Bài 4: Biểu hiện lâm sàng và bảng so sánh 5 dạng phản ứng quá liều thuốc tê", ["sA:1.1.3"]),
        ("Chương 3, Bài 4: Bệnh lý học tác động quá liều thuốc tê lên hệ thần kinh trung ương và hệ tuần hoàn", ["sA:1.1.4", "sA:Tác động lên hệ thần kinh tr", "sA:Tác động lên hệ tuần hoàn"]),
        ("Chương 3, Bài 4: Phác đồ xử trí phản ứng quá liều thuốc tê mức độ nhẹ", ["sA:1.1.5_own"]),
        ("Chương 3, Bài 4: Phác đồ xử trí phản ứng quá liều thuốc tê mức độ nặng", ["sA:1.1.5.2"]),
        ("Chương 3, Bài 4: Nồng độ, liều ống tối đa, biểu hiện lâm sàng và cách xử trí phản ứng quá liều thuốc co mạch", ["sA:1.2", "sA:Bảng 3-2. Nồng độ thuốc co m"]),
        ("Chương 3, Bài 4: Đại cương và yếu tố thuận lợi của phản ứng dị ứng thuốc tê", ["sA:1.3_own", "sA:1.3.1"]),
        ("Chương 3, Bài 4: Phân loại dị ứng Gell-Coombs và thời gian xuất hiện phản ứng dị ứng thuốc tê", ["sA:1.3.2_own", "sA:1.3.2.1", "sA:1.3.2.2"]),
        ("Chương 3, Bài 4: Dấu hiệu và triệu chứng lâm sàng của phản ứng dị ứng thuốc tê", ["sA:1.3.2.3"]),
        ("Chương 3, Bài 4: Xử trí dị ứng thuốc tê có biểu hiện ngoài da như mề đay và phù mạch", ["sA:1.3.3_own", "sA:1.3.3.1"]),
        ("Chương 3, Bài 4: Xử trí dị ứng thuốc tê có biểu hiện hô hấp như co thắt phế quản và phù thanh quản", ["sA:1.3.3.2"]),
        ("Chương 3, Bài 4: Phác đồ cấp cứu sốc phản vệ do thuốc tê", ["sA:1.3.3.3"]),
        ("Chương 3, Bài 4: Dự phòng dị ứng thuốc tê qua hỏi bệnh sử và thử nghiệm kiểm tra dị ứng dưới da", ["sA:1.3.5_own", "sA:1.3.5.1", "sA:1.3.5.2"]),
        ("Chương 3, Bài 4: Xử trí nha khoa khi bệnh nhân có tiền sử nghi ngờ dị ứng thuốc tê", ["sA:1.3.5.3"]),
        ("Chương 3, Bài 4: Xử trí nha khoa cho bệnh nhân dị ứng thật sự với thuốc tê và 12 bước dự phòng chung", ["sA:Xử trí đối với những bệnh nh", "sA:TÓM LẠI"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và dự phòng biến chứng gãy kim khi gây tê", ["sA:2_own", "sA:2.1"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và dự phòng biến chứng cứng khít hàm sau gây tê", ["sA:2.2"]),
        ("Chương 3, Bài 4: Nguyên nhân và phòng ngừa đau, nhạy cảm và cảm giác nóng rát khi gây tê", ["sA:2.3", "sA:2.4"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa tê kéo dài hay dị cảm sau gây tê", ["sA:2.5"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa liệt mặt tạm thời sau gây tê", ["sA:2.6"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí tức thời, xử trí hậu quả và phòng ngừa bọc máu sau gây tê", ["sA:2.7"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa phù và nhiễm trùng tại chỗ sau gây tê", ["sA:2.8", "sA:2.9"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa tạo mài hay vẩy tại nơi chích và tổn thương mô mềm sau gây tê", ["sA:2.10", "sA:2.11"]),
        ("Chương 3, Bài 4: Các nguyên tắc ngăn ngừa biến chứng trong nhổ răng và phẫu thuật răng miệng", ["sB:HEAD", "sB:1"]),
        ("Chương 3, Bài 4: Xử trí biến chứng mất tri giác gồm xỉu và ngất xanh trong phẫu thuật", ["sB:2_own", "sB:2.1_own", "sB:2.1.1", "sB:2.1.2", "sB:Xử trí", "sB:Bệnh nhân ở nơi có điều kiện"]),
        ("Chương 3, Bài 4: Lâm sàng và xử trí ngất trắng hay ngừng tim trong phòng mổ và ngoài trung tâm phẫu thuật", ["sB:2.1.3", "sB:Xử trí#2", "sB:Bệnh nhân ngất ở trong phòng", "sB:Bệnh nhân ngất ngoài một tru"]),
        ("Chương 3, Bài 4: Nguyên nhân và xử trí tổn thương mô mềm như rách vạt, thủng mô và bỏng môi khi nhổ răng", ["sB:2.2"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa gãy xương ổ răng và gãy lồi củ khi nhổ răng", ["sB:2.3_own", "sB:2.3.1"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa gãy xương hàm dưới khi nhổ răng", ["sB:2.3.2"]),
        ("Chương 3, Bài 4: Nguyên nhân, chẩn đoán, cách xử trí theo kích thước lỗ thông và phòng ngừa thông xoang hàm khi nhổ răng", ["sB:2.4"]),
        ("Chương 3, Bài 4: Xử trí và phòng ngừa gãy răng và lung lay răng kế bên hoặc răng đối diện khi nhổ răng", ["sB:2.5_own", "sB:2.5.1_own", "sB:2.5.1.1", "sB:2.5.1.2"]),
        ("Chương 3, Bài 4: Xử trí và phòng ngừa nhổ nhầm răng và gãy chân răng đang nhổ", ["sB:2.5.1.3", "sB:2.5.2_own", "sB:2.5.2.1"]),
        ("Chương 3, Bài 4: Xử trí chân răng cối và răng khôn hàm trên bị dời chỗ vào xoang hàm hoặc hố dưới thái dương", ["sB:2.5.2.2a"]),
        ("Chương 3, Bài 4: Xử trí chân răng hàm dưới dời chỗ vào khoang dưới hàm và răng rơi vào đường hô hấp hoặc tiêu hóa bằng thủ thuật Kohlich và Heimlich", ["sB:2.5.2.2b"]),
        ("Chương 3, Bài 4: Nguyên nhân, xử trí và phòng ngừa chấn thương các nhánh dây thần kinh V khi nhổ răng", ["sB:2.8"]),
        ("Chương 3, Bài 4: Nguyên nhân, kỹ thuật nắn chỉnh và phòng ngừa chấn thương, trật khớp thái dương hàm khi nhổ răng", ["sB:2.9"]),
        ("Chương 3, Bài 4: Nguyên nhân gây chảy máu sau nhổ răng", ["sB:3_own", "sB:3.1_own", "sB:3.1.1"]),
        ("Chương 3, Bài 4: Phác đồ xử trí chảy máu trong và sau nhổ răng", ["sB:3.1.2"]),
        ("Chương 3, Bài 4: Phòng ngừa chảy máu sau nhổ răng qua hỏi bệnh sử, 5 nhóm thuốc chữ A và bệnh toàn thân", ["sB:3.1.3a"]),
        ("Chương 3, Bài 4: Xét nghiệm đông máu Prothrombin và INR trước nhổ răng và cách xử trí vết bầm máu sau phẫu thuật", ["sB:3.1.3b"]),
        ("Chương 3, Bài 4: Chậm lành thương do nhiễm trùng sau nhổ răng và hở vết thương", ["sB:3.2_own", "sB:3.2.1", "sB:3.2.2"]),
        ("Chương 3, Bài 4: Nguyên nhân, triệu chứng, điều trị và phòng ngừa viêm ổ răng khô sau nhổ răng", ["sB:3.2.3"]),
    ],
    "YDS1_C4_B01": [
        ("Chương 4, Bài 1: Lưu ý và cách xử trí khi nhổ răng cho trẻ em và người lớn tuổi", ["s0:ROOT", "s0:1"]),
        ("Chương 4, Bài 1: Lưu ý nhổ răng cho phụ nữ có thai và danh mục thuốc chống chỉ định trong thai kỳ", ["s0:2_own", "s0:2.1"]),
        ("Chương 4, Bài 1: Lưu ý nhổ răng, thuốc dùng cho phụ nữ cho con bú và phụ nữ đang có kinh nguyệt", ["s0:2.2", "s0:2.3", "s0:TÓM LẠI"]),
    ],
    "YDS1_C4_B02": [
        ("Chương 4, Bài 2: Chứng nghiện rượu, nồng độ rượu trong máu và biến chứng tiêu hóa, tim mạch", ["s0:1"]),
        ("Chương 4, Bài 2: Các nguy cơ chảy máu, nhiễm trùng và khó tê khi nhổ răng hoặc phẫu thuật cho người nghiện rượu", ["s0:2"]),
        ("Chương 4, Bài 2: Chẩn đoán xác định và chuẩn bị nhổ răng, phẫu thuật cho người nghiện rượu", ["s0:3", "s0:4"]),
    ],
    "YDS1_C4_B03": [
        ("Chương 4, Bài 3: Nguy cơ nhiễm trùng và chảy máu khi nhổ răng cho bệnh nhân tim mạch", ["s0:1_own", "s0:1.1", "s0:1.2"]),
        ("Chương 4, Bài 3: Nguy cơ ngất, loạn nhịp tim, bệnh tim giả và bệnh mạch máu khi nhổ răng cho bệnh nhân tim mạch", ["s0:1.3", "s0:1.4"]),
        ("Chương 4, Bài 3: Khai thác bệnh sử và khám lâm sàng xác định bệnh nhân có bệnh tim mạch", ["s0:2"]),
        ("Chương 4, Bài 3: Quy trình chuẩn bị nhổ răng cho bệnh nhân tim mạch", ["s0:3"]),
        ("Chương 4, Bài 3: Các lưu ý về sử dụng thuốc tim mạch, thuốc tê, thuốc an thần và thuốc cầm máu khi nhổ răng ở bệnh nhân tim mạch", ["s0:Thuốc bệnh nhân tim mạch đan", "s0:Thuốc cầm máu tại chỗ:"]),
        ("Chương 4, Bài 3: Triệu chứng và phác đồ thuốc xử trí cấp cứu sốc phản vệ", ["sP:HEAD", "sP:1", "sP:2", "sP:A. Xử trí tại chỗ", "sP:B. Tùy theo điều kiện trang ", "sP:CHÚ Ý"]),
    ],
    "YDS1_C4_B04": [
        ("Chương 4, Bài 4: Sinh lý học của quá trình cầm máu qua thì mạch máu, thì tiểu cầu và thì huyết tương", ["s0:1"]),
        ("Chương 4, Bài 4: Bệnh học rối loạn cầm máu thì mạch máu và thì tiểu cầu", ["s0:2_own", "s0:2.1", "s0:2.2"]),
        ("Chương 4, Bài 4: Bệnh học rối loạn cầm máu thì huyết tương gồm rối loạn hình thành Thromboplastin, Thrombin và Fibrinogen", ["s0:2.3"]),
        ("Chương 4, Bài 4: Phương pháp khai thác bệnh sử, khám lâm sàng và cận lâm sàng để phát hiện bệnh nhân có nguy cơ rối loạn đông máu", ["s0:3"]),
        ("Chương 4, Bài 4: Quy trình chuẩn bị nhổ răng cho bệnh nhân có bệnh chảy máu", ["s0:4"]),
    ],
    "YDS1_C4_B05": [
        ("Chương 4, Bài 5: Nguy cơ khi nhổ răng cho bệnh nhân đang bị viêm nhiễm tại chỗ và toàn thân", ["s0:1"]),
        ("Chương 4, Bài 5: Cách xử trí trước, trong và sau khi nhổ răng cho bệnh nhân đang bị viêm nhiễm", ["s0:2"]),
    ],
    "YDS1_C4_B06": [
        ("Chương 4, Bài 6: Sơ lược bệnh đái tháo đường loại I, loại II và tiểu đường thai kỳ", ["s0:1_own", "s0:1.1"]),
        ("Chương 4, Bài 6: Các nguy cơ khi nhổ răng cho bệnh nhân đái tháo đường", ["s0:1.2"]),
        ("Chương 4, Bài 6: Dấu hiệu chẩn đoán bệnh nhân đái tháo đường trước khi nhổ răng", ["s0:2"]),
        ("Chương 4, Bài 6: Quy trình chuẩn bị và phác đồ xử trí nhổ răng cho bệnh nhân đái tháo đường loại I và loại II", ["s0:3"]),
    ],
    "YDS1_C4_B07": [
        ("Chương 4, Bài 7: Đại cương ảnh hưởng của tia xạ lên xoang miệng và tác động đối với niêm mạc miệng", ["s0:1_own", "s0:1.1_own", "s0:1.1.1"]),
        ("Chương 4, Bài 7: Ảnh hưởng của tia xạ đối với tuyến nước bọt, xương hàm và các ảnh hưởng khác", ["s0:1.1.2", "s0:1.1.3", "s0:1.1.4"]),
        ("Chương 4, Bài 7: Đánh giá tình trạng răng miệng bệnh nhân trước khi xạ trị", ["s0:1.2_own", "s0:1.2.1"]),
        ("Chương 4, Bài 7: Chăm sóc răng miệng trước, trong và sau khi xạ trị", ["s0:1.2.2"]),
        ("Chương 4, Bài 7: Quy trình và nguyên tắc nhổ răng trước xạ trị và nhổ răng sau xạ trị", ["s0:1.2.3", "s0:1.2.4"]),
        ("Chương 4, Bài 7: Chăm sóc bệnh nhân hoại tử xương hàm đang tiến triển do tia xạ", ["s0:1.2.5"]),
        ("Chương 4, Bài 7: Thực hiện cấy ghép implant trên bệnh nhân xạ trị", ["s0:1.2.6"]),
        ("Chương 4, Bài 7: Xử trí răng sâu và mang hàm giả ở bệnh nhân sau xạ trị", ["s0:1.2.7"]),
        ("Chương 4, Bài 7: Ảnh hưởng của thuốc hóa trị ung thư lên niêm mạc miệng, hệ tạo máu và hệ vi khuẩn miệng", ["s0:2_own", "s0:2.1"]),
        ("Chương 4, Bài 7: Cách xử trí và chăm sóc răng miệng cho bệnh nhân đang điều trị hóa trị", ["s0:2.2"]),
    ],
}


def matches_spec(block_key: str, spec: str) -> bool:
    if spec.endswith("_own"):
        return block_key == spec[:-4]
    if block_key == spec:
        return True
    sub_s, key_s = spec.split(":", 1)
    sub_b, key_b = block_key.split(":", 1)
    if sub_s != sub_b:
        return False
    return key_b.startswith(key_s + ".")


def format_block_text(block: dict[str, Any], include_heading: bool = True) -> str:
    body = "\n".join(block["lines"]).strip()
    if block["key"].endswith(":ROOT") or block["heading"] == "NỘI DUNG":
        return body
    h = block["heading"].strip()
    if not include_heading or not h:
        return body
    if body:
        return f"{h}\n{body}"
    return h


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    encoder = LocalE5Embeddings(batch_size=32, threads=6, device="cpu")
    all_parents: list[dict[str, Any]] = []

    for lesson_id, plan in YDS1_PARENT_PLAN.items():
        md_path = YDS1_DIR / f"{lesson_id}.md"
        txt = clean_inline_latex(md_path.read_text(encoding="utf-8"))

        for rx, repl in TABLE_PROSE_MAP.get(lesson_id, []):
            txt, n = re.subn(rx, repl, txt)
            if n == 0:
                raise ValueError(f"{lesson_id}: table regex did not match: {rx[:70]}")
        if re.search(r"(?m)^\|.+\|$", txt):
            leftover = re.findall(r"(?m)^\|.+\|$", txt)[:3]
            raise ValueError(f"{lesson_id}: leftover pipe table rows: {leftover}")

        blocks = parse_yds1_blocks(lesson_id, txt)
        claimed = [False] * len(blocks)
        prev_end = -1

        for p_idx, (natural_title, specs) in enumerate(plan, 1):
            matched_indices = []
            for bi, blk in enumerate(blocks):
                if claimed[bi]:
                    continue
                if any(matches_spec(blk["key"], sp) for sp in specs):
                    matched_indices.append(bi)
                    claimed[bi] = True

            if not matched_indices:
                avail = [(i, b["key"], b["heading"][:30]) for i, b in enumerate(blocks) if not claimed[i]]
                raise ValueError(f"{lesson_id} parent #{p_idx} ({natural_title}) matched 0 blocks! specs={specs} avail={avail[:8]}")

            non_empty_between = [
                k for k in range(matched_indices[0], matched_indices[-1] + 1)
                if k not in matched_indices and any(l.strip() for l in blocks[k]["lines"])
            ]
            if non_empty_between:
                raise ValueError(
                    f"{lesson_id} parent #{p_idx} ({natural_title}) NON-CONTIGUOUS: matched={matched_indices}, gap={[(k, blocks[k]['key']) for k in non_empty_between]}"
                )
            if matched_indices[0] <= prev_end:
                raise ValueError(
                    f"{lesson_id} parent #{p_idx} ({natural_title}) OUT OF ORDER: starts at {matched_indices[0]} <= {prev_end}"
                )
            prev_end = matched_indices[-1]

            parts: list[str] = []
            notes_all: list[str] = []
            pages: set[int] = set()
            keys_included: list[str] = []
            for bi in matched_indices:
                blk = blocks[bi]
                pages.update(blk["pages"])
                keys_included.append(blk["key"])
                notes_all.extend(blk.get("notes") or [])
                if blk["key"].endswith(":HEAD") and not any(l.strip() for l in blk["lines"]):
                    continue
                frag = format_block_text(blk, include_heading=True).strip()
                if frag:
                    parts.append(frag)

            body = finalize_parent_body("\n\n".join(parts), notes_all)
            full_text = f"{natural_title}\n{body}"
            tok_len = encoder.token_lengths(["passage: " + full_text])[0]

            all_parents.append(
                {
                    "parent_id": f"{lesson_id}:p{p_idx:02d}",
                    "book": "YDS1",
                    "book_title": "Phẫu thuật miệng Tập 1 (ĐH Y Dược TP.HCM)",
                    "chapter_id": lesson_id,
                    "title": natural_title,
                    "source_keys": keys_included,
                    "pages": sorted(pages),
                    "chars": len(full_text),
                    "e5_tokens": int(tok_len),
                    "content": full_text,
                }
            )

        # Verify ZERO unclaimed non-empty blocks
        unclaimed = []
        for bi, blk in enumerate(blocks):
            if not claimed[bi]:
                body = "\n".join(blk["lines"]).strip()
                if body and body not in {"**NỘI DUNG**", "---"}:
                    unclaimed.append((blk["key"], blk["heading"], len(body)))
        if unclaimed:
            raise ValueError(f"{lesson_id}: UNCLAIMED non-empty blocks: {unclaimed}")

    out_jsonl = OUT_DIR / "parents.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    toks = sorted(p["e5_tokens"] for p in all_parents)
    n = len(toks)
    print(f"YDS1 Parents built: {n} parents | ZERO dropped blocks | ZERO pipe tables remaining")
    print(
        f"E5 token stats: min={toks[0]} | p25={toks[n//4]} | med={toks[n//2]} | "
        f"p75={toks[int(n*0.75)]} | p90={toks[int(n*0.9)]} | max={toks[-1]}"
    )
    over_1050 = [p for p in all_parents if p["e5_tokens"] > 1050]
    under_120 = [p for p in all_parents if p["e5_tokens"] < 120]
    print(f"Parents > 1050 E5 tokens: {len(over_1050)}")
    for p in over_1050:
        print(f"  [>1050] {p['parent_id']} ({p['e5_tokens']} tok): {p['title']}")
    print(f"Parents < 120 E5 tokens: {len(under_120)}")
    for p in under_120:
        print(f"  [<120]  {p['parent_id']} ({p['e5_tokens']} tok): {p['title']}")


if __name__ == "__main__":
    main()
