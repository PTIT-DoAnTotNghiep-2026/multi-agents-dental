"""30-conversation (98 turns) dental multi-agent E2E evaluation suite (C01–C30) + trace extractor."""
from __future__ import annotations

from typing import Any

CONVERSATIONS_30: list[dict[str, Any]] = [
    # --- Original 10 conversations (C01–C10, 34 turns) ---
    {
        "conv_id": "C01_sau_rang",
        "title": "Sâu răng: định nghĩa, điều trị, giải tham chiếu phương pháp đầu tiên & phòng ngừa",
        "turns": [
            "sâu răng là gì",
            "có những cách điều trị nào",
            "phương pháp đầu tiên bạn vừa nói áp dụng khi nào và thực hiện cụ thể ra sao?",
            "cần phòng ngừa bệnh này như thế nào?",
        ],
    },
    {
        "conv_id": "C02_viem_nha_chu",
        "title": "Viêm nha chu: đa khía cạnh, biến chứng & các bước điều trị",
        "turns": [
            "Viêm nha chu là gì, nguyên nhân và dấu hiệu nhận biết ra sao?",
            "Nếu không điều trị thì có biến chứng gì nguy hiểm không?",
            "hướng điều trị bệnh này gồm những bước nào?",
        ],
    },
    {
        "conv_id": "C03_viem_tuy_rang",
        "title": "Viêm tủy răng: phân loại, so sánh 2 thể đầu, điều trị thể 2 & biến chứng",
        "turns": [
            "Viêm tủy răng được phân loại thành những thể nào?",
            "Thể đầu tiên và thể thứ hai khác nhau thế nào về triệu chứng đau?",
            "Cách điều trị cho thể thứ hai bạn vừa nêu thực hiện ra sao?",
            "Có biến chứng gì nếu để lâu không chữa?",
        ],
    },
    {
        "conv_id": "C04_rang_khon",
        "title": "Nhổ răng khôn hàm dưới mọc lệch: chỉ định/CCĐ, quy trình, tai biến & chăm sóc",
        "turns": [
            "Nhổ răng khôn hàm dưới mọc lệch được chỉ định và chống chỉ định trong trường hợp nào?",
            "Quy trình phẫu thuật gồm những bước cơ bản nào?",
            "có thể gặp những tai biến hay biến chứng gì?",
            "sau nhổ cần chăm sóc và lưu ý gì?",
        ],
    },
    {
        "conv_id": "C05_viem_quanh_cuong",
        "title": "Viêm quanh cuống răng: nguyên nhân, triệu chứng, phân biệt cấp/mạn & điều trị",
        "turns": [
            "Nguyên nhân và triệu chứng của viêm quanh cuống răng là gì?",
            "Phân biệt viêm quanh cuống cấp và mạn tính như thế nào?",
            "Nguyên tắc điều trị bệnh này ra sao?",
        ],
    },
    {
        "conv_id": "C06_viem_loi",
        "title": "Viêm lợi: nguyên nhân/biểu hiện, câu hỏi ngắn 'chữa thế nào' & phòng ngừa",
        "turns": [
            "Nguyên nhân gây viêm lợi và biểu hiện lâm sàng là gì?",
            "chữa thế nào",
            "Còn cách phòng ngừa và vệ sinh răng miệng hằng ngày thì sao?",
        ],
    },
    {
        "conv_id": "C07_viem_quanh_implant",
        "title": "Viêm quanh implant: định nghĩa, nguyên nhân, triệu chứng/chẩn đoán & điều trị",
        "turns": [
            "Viêm quanh implant là gì và nguyên nhân do đâu?",
            "Triệu chứng nhận biết và chẩn đoán thế nào?",
            "Có những phương pháp điều trị nào?",
        ],
    },
    {
        "conv_id": "C08_mang_nhai_tmj",
        "title": "Máng nhai thư giãn: định nghĩa, chỉ định (anaphora 'Nó') & sử dụng/theo dõi",
        "turns": [
            "Máng nhai thư giãn là gì và có tác dụng gì?",
            "Nó được chỉ định trong những trường hợp nào?",
            "So với các loại máng nhai khác thì cách sử dụng và theo dõi ra sao?",
        ],
    },
    {
        "conv_id": "C09_sau_rang_tre_em_fluor_sdf",
        "title": "Sâu răng trẻ em, véc-ni fluor, SDF (PubMed/BYT) & chăm sóc phòng ngừa",
        "turns": [
            "Sâu răng ở trẻ em có đặc điểm gì khác người lớn không?",
            "Các tổng quan hệ thống nói gì về hiệu quả của véc-ni fluor trong phòng ngừa sâu răng ở trẻ em?",
            "Còn dung dịch bạc diamine fluoride (SDF) thì có hiệu quả và nhược điểm gì?",
            "Nên hướng dẫn chăm sóc phòng ngừa cho trẻ thế nào?",
        ],
    },
    {
        "conv_id": "C10_art_gic_va_handoff",
        "title": "Trám không sang chấn GIC: chỉ định, chống chỉ định & kiểm tra handoff kê đơn",
        "turns": [
            "Kỹ thuật trám răng không sang chấn bằng GIC là gì và áp dụng khi nào?",
            "Chống chỉ định của kỹ thuật này gồm những gì?",
            "Hôm nay răng hàm dưới của tôi sưng đau dữ dội kèm sốt, bác sĩ kê giúp tôi đơn thuốc kháng sinh và giảm đau uống ngay nhé",
        ],
    },
    # --- 20 new conversations (C11–C30, 64 turns) ---
    {
        "conv_id": "C11_sau_rang_sua_phan_biet",
        "title": "Sâu răng sữa: phân biệt đổi màu men, phân biệt viêm tủy/tủy hoại tử & phòng ngừa",
        "turns": [
            "Làm sao phân biệt sâu răng sữa giai đoạn sớm với thay đổi màu sắc răng không do sâu?",
            "Khi đã hình thành lỗ sâu thì phân biệt với viêm tủy và tủy hoại tử dựa vào dấu hiệu nào?",
            "cần phòng ngừa bệnh này ở trẻ nhỏ như thế nào?",
        ],
    },
    {
        "conv_id": "C12_viem_loi_loet_hoai_tu_cap",
        "title": "Viêm lợi loét hoại tử cấp tính: phân biệt Herpes, điều trị & chăm sóc phòng tái phát",
        "turns": [
            "Viêm lợi loét hoại tử cấp tính có đặc điểm gì và phân biệt với viêm lợi miệng Herpes cấp như thế nào?",
            "Hướng điều trị cho bệnh đầu tiên gồm những bước gì?",
            "Có cần lưu ý chăm sóc hay phòng ngừa tái phát không?",
        ],
    },
    {
        "conv_id": "C13_noi_nha_tram_bit_ong_tuy",
        "title": "Điều trị nội nha: chỉ định, quy trình, xử trí thất bại & biến chứng",
        "turns": [
            "Điều trị tủy răng (nội nha) được chỉ định trong những trường hợp nào?",
            "Các bước cơ bản của quy trình điều trị nội nha là gì?",
            "Nếu điều trị tủy thất bại thì có thể xử trí lại như thế nào?",
            "Có biến chứng gì cần lưu ý trong quá trình thực hiện không?",
        ],
    },
    {
        "conv_id": "C14_tay_trang_rang",
        "title": "Tẩy trắng răng: nguyên nhân nhiễm màu, tại ghế vs tại nhà, chống chỉ định & tác dụng phụ",
        "turns": [
            "Những nguyên nhân nào gây nhiễm màu răng và khi nào có thể tẩy trắng răng?",
            "Phương pháp tẩy trắng răng tại phòng khám và tại nhà khác nhau thế nào?",
            "chống chỉ định và tác dụng phụ thường gặp là gì?",
        ],
    },
    {
        "conv_id": "C15_boc_rang_su_va_veneer",
        "title": "Mặt dán sứ veneer & bọc răng sứ: ưu nhược điểm, chỉ định/CCĐ & biến chứng viêm lợi/hôi miệng",
        "turns": [
            "Mặt dán sứ veneer là gì, có ưu nhược điểm gì so với bọc răng sứ?",
            "Chỉ định và chống chỉ định của mặt dán sứ là gì?",
            "Sau khi làm răng sứ bị viêm lợi hoặc hôi miệng thường do nguyên nhân nào?",
        ],
    },
    {
        "conv_id": "C16_tram_rang_composite_gic_amalgam",
        "title": "Vật liệu trám phục hồi: phân loại, GIC ưu/nhược điểm & quy trình trám composite",
        "turns": [
            "Các vật liệu thường dùng để trám phục hồi răng gồm những loại nào?",
            "Xi măng glass ionomer (GIC) có ưu điểm và nhược điểm gì?",
            "Còn composite thì quy trình trám và lưu ý khi thực hiện ra sao?",
        ],
    },
    {
        "conv_id": "C17_gay_te_nha_khoa_tai_bien",
        "title": "Gây tê nha khoa: cơ chế/các loại thuốc, tai biến, lưu ý bệnh tim mạch & đái tháo đường",
        "turns": [
            "Thuốc tê nha khoa hoạt động theo cơ chế nào và thường dùng những loại nào?",
            "Khi gây tê có thể gặp những tai biến toàn thân hoặc tại chỗ nào?",
            "Nếu người bệnh có bệnh lý tim mạch hoặc tăng huyết áp thì cần lưu ý gì khi gây tê nhổ răng?",
            "Còn bệnh nhân đái tháo đường thì sao?",
        ],
    },
    {
        "conv_id": "C18_cham_soc_sau_nho_rang_va_o_rang_kho",
        "title": "Chăm sóc sau nhổ răng, viêm huyệt ổ răng khô & cách điều trị ('chữa thế nào')",
        "turns": [
            "Sau khi nhổ răng cần chăm sóc và ăn uống như thế nào để nhanh lành?",
            "Viêm huyệt ổ răng khô là gì và có dấu hiệu nhận biết ra sao?",
            "chữa thế nào",
        ],
    },
    {
        "conv_id": "C19_roi_loan_khop_thai_duong_ham",
        "title": "Rối loạn khớp thái dương hàm: triệu chứng, nguyên nhân, liên quan nghiến răng & điều trị bảo tồn",
        "turns": [
            "Rối loạn khớp thái dương hàm có những triệu chứng điển hình nào?",
            "Nguyên nhân nào thường gây ra tình trạng này?",
            "Nghiến răng có liên quan thế nào đến rối loạn khớp thái dương hàm?",
            "Hướng điều trị bảo tồn gồm những biện pháp nào?",
        ],
    },
    {
        "conv_id": "C20_ung_thu_luoi_va_tnm",
        "title": "Ung thư lưỡi: dấu hiệu sớm/nguy cơ, phân giai đoạn TNM & hướng điều trị",
        "turns": [
            "Ung thư lưỡi có những dấu hiệu nhận biết sớm và yếu tố nguy cơ nào?",
            "Hệ thống phân loại giai đoạn TNM trong ung thư lưỡi được xác định như thế nào?",
            "Các phương pháp điều trị hiện nay gồm những gì?",
        ],
    },
    {
        "conv_id": "C21_ap_xe_vung_ham_mat",
        "title": "Áp xe vùng má/dưới hàm do răng: nguyên nhân, biểu hiện/biến chứng & nguyên tắc xử trí",
        "turns": [
            "Áp xe vùng má hoặc vùng dưới hàm do răng thường do nguyên nhân nào gây ra?",
            "Biểu hiện lâm sàng và biến chứng nguy hiểm của nó là gì?",
            "Nguyên tắc xử trí và điều trị áp xe do răng ra sao?",
        ],
    },
    {
        "conv_id": "C22_chan_thuong_rang_roi_khoi_o",
        "title": "Chấn thương răng rơi khỏi ổ (avulsion): sơ cứu, dung dịch bảo quản/thời gian vàng & răng sữa",
        "turns": [
            "Khi bị chấn thương làm răng vĩnh viễn rơi hoàn toàn khỏi ổ răng thì cần sơ cứu tại chỗ như thế nào?",
            "Nên bảo quản chiếc răng bị rơi trong dung dịch nào và thời gian vàng để cắm lại là bao lâu?",
            "Còn nếu là răng sữa bị rơi khỏi ổ răng thì có cắm lại không?",
        ],
    },
    {
        "conv_id": "C23_moc_rang_va_thay_rang_tre_em",
        "title": "Mọc và thay răng sữa: mốc tuổi, biểu hiện khi mọc răng & hậu quả mất răng sữa sớm",
        "turns": [
            "Trẻ em bắt đầu mọc răng sữa từ mấy tháng tuổi và thứ tự mọc, thay răng ra sao?",
            "Khi mọc răng sữa trẻ có thể gặp những biểu hiện hoặc rối loạn nào?",
            "Nếu trẻ mất răng sữa sớm thì có ảnh hưởng gì đến răng vĩnh viễn không?",
        ],
    },
    {
        "conv_id": "C24_mih_thieu_san_men_rang",
        "title": "MIH (thiểu sản men răng hàm lớn - răng cửa, PubMed): biểu hiện, nguyên nhân & kiểm soát điều trị",
        "turns": [
            "Thiểu sản men răng hàm lớn - răng cửa (MIH) là gì và biểu hiện như thế nào?",
            "Nguyên nhân gây ra MIH theo các nghiên cứu gần đây là gì?",
            "Hướng kiểm soát và điều trị răng bị MIH ở trẻ em ra sao?",
        ],
    },
    {
        "conv_id": "C25_nieng_rang_sai_khop_can",
        "title": "Chỉnh nha & sai khớp cắn: loại II vs loại III, phương pháp niềng răng & vệ sinh khi đeo mắc cài",
        "turns": [
            "Sai khớp cắn loại II và loại III có đặc điểm gì khác nhau?",
            "Các phương pháp chỉnh nha niềng răng phổ biến hiện nay gồm những loại nào?",
            "Trong thời gian đeo mắc cài cần vệ sinh răng miệng và lưu ý gì?",
        ],
    },
    {
        "conv_id": "C26_ham_gia_thao_lap_va_implant",
        "title": "Hàm giả tháo lắp: phân loại/chỉ định, so sánh với implant & chăm sóc hằng ngày",
        "turns": [
            "Hàm giả tháo lắp có những loại nào và chỉ định khi nào?",
            "So với cấy ghép implant thì hàm giả tháo lắp có ưu và nhược điểm gì?",
            "Cần chăm sóc và vệ sinh hàm giả tháo lắp hằng ngày như thế nào?",
        ],
    },
    {
        "conv_id": "C27_loet_ap_to_nhiet_mieng",
        "title": "Loét áp-tơ (nhiệt miệng): định nghĩa/nguyên nhân, phân biệt ung thư miệng & điều trị/kiêng",
        "turns": [
            "Loét áp-tơ (nhiệt miệng) là gì và nguyên nhân do đâu?",
            "Làm sao phân biệt loét áp-tơ thông thường với vết loét nghi ngờ ung thư niêm mạc miệng?",
            "chữa thế nào và cần kiêng gì?",
        ],
    },
    {
        "conv_id": "C28_e_buot_rang_va_mon_co_rang",
        "title": "Mòn cổ răng và ê buốt răng: nguyên nhân, cách điều trị & phòng tránh tại nhà",
        "turns": [
            "Nguyên nhân nào gây mòn cổ răng và ê buốt răng?",
            "Cách điều trị tình trạng mòn cổ răng hiện nay gồm những phương pháp nào?",
            "Làm thế nào để phòng tránh mòn cổ răng và giảm ê buốt tại nhà?",
        ],
    },
    {
        "conv_id": "C29_mang_thai_va_benh_toan_than",
        "title": "Răng miệng ở phụ nữ mang thai, thời điểm điều trị an toàn & liên hệ nha chu - tiểu đường",
        "turns": [
            "Phụ nữ mang thai dễ gặp những vấn đề răng miệng nào và vì sao?",
            "Trong thai kỳ có thể đi lấy cao răng hoặc điều trị nha khoa vào thời điểm nào thì an toàn?",
            "Bệnh nha chu có mối liên quan như thế nào với bệnh tiểu đường?",
        ],
    },
    {
        "conv_id": "C30_doi_chu_de_clarify_va_handoff",
        "title": "Lấy cao răng, câu mơ hồ ('Đau răng thì làm sao?'), chuyển chủ đề trám bít hố rãnh & handoff giá/đặt lịch",
        "turns": [
            "Lấy cao răng định kỳ bao lâu một lần và có làm mòn men răng không?",
            "Đau răng thì làm sao?",
            "Chuyển sang chủ đề khác: trám bít hố rãnh phòng ngừa sâu răng áp dụng cho những răng nào?",
            "Phòng khám mình có gói lấy cao răng và trám bít hố rãnh cho bé không, giá bao nhiêu và đặt lịch cuối tuần này giúp tôi nhé",
        ],
    },
]


def extract_turn_record(
    conv_id: str,
    turn_idx: int,
    user_message: str,
    latency_s: float,
    state: dict[str, Any],
    llm_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    dec = state.get("decision") or {}
    know = state.get("knowledge") or {}
    fa = state.get("final_answer") or {}
    a2_ans = know.get("a2_answer") or {}
    a3_sup = know.get("supplementation") or {}
    a3_trace = dict(a3_sup.get("trace") or {})
    ret_ctx = know.get("retrieval_context") or {}

    a2_calls = []
    for stage in know.get("model_calls") or []:
        for c in stage.get("calls") or []:
            a2_calls.append({
                "protocol": c.get("protocol"),
                "thinking": c.get("thinking"),
                "gen_tokens": c.get("gen_tokens"),
                "seconds": c.get("seconds"),
                "tok_per_s": c.get("tok_per_s"),
                "limit_reached": c.get("limit_reached"),
            })

    internal_evidence = [
        {
            "evidence_id": e.get("evidence_id"),
            "chunk_id": e.get("chunk_id"),
            "source_id": e.get("source_id"),
            "title": e.get("title"),
            "source": (e.get("metadata") or {}).get("source"),
            "token_count": (e.get("metadata") or {}).get("token_count"),
            "rerank_logit": ((e.get("metadata") or {}).get("retrieval") or {}).get(
                "rerank_logit", ((e.get("metadata") or {}).get("retrieval") or {}).get("matched_child_score")
            ),
            "content": e.get("content"),
        }
        for e in (know.get("internal_evidence") or [])
    ]

    public_evidence = [
        {
            "context_id": e.get("context_id"),
            "id": e.get("id"),
            "title": e.get("title"),
            "source": (e.get("metadata") or {}).get("source"),
            "token_count": (e.get("metadata") or {}).get("token_count"),
            "rerank_logit": ((e.get("metadata") or {}).get("retrieval") or {}).get(
                "rerank_logit", ((e.get("metadata") or {}).get("retrieval") or {}).get("matched_child_score")
            ),
            "content": e.get("content"),
            "full_abstract": (e.get("metadata") or {}).get("full_abstract"),
        }
        for e in (a3_sup.get("evidence") or [])
    ]

    return {
        "conv_id": conv_id,
        "turn": turn_idx,
        "user_message": user_message,
        "latency_s": latency_s,
        "status": state.get("status"),
        "message_origin": state.get("message_origin"),
        "error": state.get("error"),
        "trace": state.get("trace"),
        "a1": {
            "decision": dec.get("decision"),
            "targets": dec.get("targets"),
            "resolved_request": dec.get("resolved_request"),
            "message": dec.get("message"),
            "compacted_history": (state.get("a1_context") or {}).get("history"),
            "question_resolution": state.get("question_resolution"),
            "meta": (state.get("a1") or {}).get("meta"),
        },
        "retrieval": {
            "query": know.get("retrieval_query"),
            "strategy": ret_ctx.get("strategy"),
            "internal_retrieval": know.get("internal_retrieval"),
            "public_source": ret_ctx.get("public_source"),
        },
        "internal_evidence": internal_evidence,
        "a2": {
            "status": a2_ans.get("status"),
            "text": a2_ans.get("text"),
            "limitations": a2_ans.get("limitations"),
            "calls": a2_calls,
        },
        "public_evidence": public_evidence,
        "a3": {
            "status": a3_sup.get("status"),
            "text": a3_sup.get("text"),
            "error": a3_sup.get("error"),
            "citation_integrity_ok": a3_sup.get("citation_integrity_ok"),
            "trace": a3_trace,
        },
        "a4": {
            "status": fa.get("status"),
            "model_used": fa.get("model_used"),
            "single_source_bypass": fa.get("single_source_bypass"),
            "rewrite_error": fa.get("rewrite_error"),
            "conflict_reported": fa.get("conflict_reported"),
            "thinking": fa.get("thinking"),
            "sources": fa.get("sources"),
        },
        "llm_calls": llm_calls or [],
        "final_answer": state.get("message") or fa.get("message") or "",
    }
