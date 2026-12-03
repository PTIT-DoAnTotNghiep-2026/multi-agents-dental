# Hệ thống Multi-Agent hỗ trợ tra cứu kiến thức Răng Hàm Mặt

Repo lưu mã nguồn, dữ liệu, tập huấn luyện, các LoRA adapter và kết quả thực nghiệm của đồ án xây dựng hệ thống hỏi đáp chuyên ngành Răng Hàm Mặt theo mô hình đa tác tử (Multi-Agent) kết hợp truy xuất tài liệu phân cấp Parent-Child RAG.

## 1. Tổng quan kiến trúc

Hệ thống dùng LangGraph (`src/graph/assistant_pipeline.py` và `src/graph/knowledge_workflow.py`) để điều phối qua 5 agent chuyên trách:

| Tác tử | Vai trò | Mô hình nền | Adapter trong repo | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | Điều phối hội thoại & định tuyến | `Qwen/Qwen3-1.7B` | `adapters/a1_qwen3_17b_v5` | Phân loại `route`, `clarify`, `handoff`, `out_of_scope`, `respond`; giữ ngữ cảnh `<= 3` lượt gần nhất. |
| **A2** | Trả lời từ kho giáo trình nội bộ | `Qwen/Qwen3-4B` | `adapters/a2_qwen3_4b_v4` | Truy xuất Hybrid (Dense `multilingual-e5-small` + BM25 + Cross-Encoder reranker + Parent-Child), suy luận `<think>` và trích dẫn `[Ix]`. |
| **A3** | Bổ sung từ tài liệu công khai | `Qwen/Qwen3-4B` | `adapters/a3_qwen3_4b_v5` | Truy xuất hướng dẫn Bộ Y tế (`public_byt_v2`) kết hợp tìm kiếm PubMed/EuropePMC và dịch tóm tắt Anh-Việt, trích dẫn `[Px]`. |
| **A4** | Tổng hợp & đối chiếu nguồn | `Qwen/Qwen3-4B` | `adapters/a4_qwen3_4b_v2` | Hợp nhất kết quả A2 và A3, tách xung đột thực sự, bỏ ý trùng và giữ nguyên trích dẫn `[Ix]`/`[Px]`. |
| **A5** | Đọc và mô tả hình ảnh nha khoa | `Qwen/Qwen2-VL-2B-Instruct` | `adapters/a5_qwen2_vl_2b` | Trích xuất chữ trên phiếu khám/đơn thuốc hoặc mô tả sơ bộ ảnh nha khoa trước khi chuyển tiếp sang A1/A2. |

### Luồng xử lý chính

1. **Tiếp nhận đầu vào**: Giao diện web (`src/web/`) lưu lịch sử hội thoại trên trình duyệt (`localStorage`), đồng bộ ngữ cảnh về backend qua `POST /api/session`, hỗ trợ đính kèm ảnh và hiển thị trạng thái xử lý theo từng agent.
2. **Định tuyến (A1)**: A1 nhận câu hỏi hiện tại cùng tối đa 3 lượt gần nhất (`src/agents/question_context.py`). Nếu thiếu thông tin sẽ hỏi lại (`clarify`), nếu người dùng yêu cầu kê đơn/chẩn đoán trực tiếp sẽ chuyển hướng (`handoff`), nếu có ảnh sẽ gọi A5 trước rồi quay lại A1.
3. **Truy xuất & Trả lời nội bộ (A2)**: `InternalHybridRetriever` kết hợp tìm kiếm ngữ nghĩa trên `e5_small_internal_v4` và BM25, mở rộng truy vấn theo từ điển đồng nghĩa (`config/dental_search_terms.json`), sau đó ghép các chunk đạt ngưỡng về văn bản cha (`parents.jsonl`) để A2 trả lời kèm trích dẫn `[I1], [I2]...`.
4. **Bổ sung nguồn mở (A3)**: Khi câu trả lời của A2 còn thiếu ý hoặc cần đối chiếu phác đồ công khai, `OpenSupplementAgent` tìm trước trên kho Bộ Y tế (`e5_small_public_byt_v2`), nếu chưa đủ mới truy vấn PubMed/EuropePMC và dịch tóm tắt sang tiếng Việt (có cache ở `data/cache/pubmed_en2vi_cache.json`).
5. **Tổng hợp (A4)**: `SupplementSynthesisAgent` đối chiếu câu trả lời và tập bằng chứng của A2/A3, giữ nguyên thông tin khi chỉ có một nguồn hoặc nêu rõ điểm khác biệt nếu hai nguồn có xung đột thực sự.

![Giao diện ứng dụng web](results/figures/ui_demo.png)

## 2. Dữ liệu và quy trình xử lý (`data/` & `scripts/data_pipeline/`)

Dữ liệu trong repo được chuẩn bị qua 3 bước (không kèm trọng số mô hình nền):

1. **Dữ liệu thô (`data/raw/`, lưu trữ trên Google Drive)**:
   - `data/raw/internal/`: 6 giáo trình Răng Hàm Mặt (ĐH Y Dược Huế, Học viện Quân Y, Cắn khớp học RHM Tập 1, Chữa răng Nội nha Tập 1 & 2, Phẫu thuật miệng - Nhổ răng YDS Tập 1).
   - `data/raw/public_v1/byt/`: 3 tài liệu hướng dẫn chẩn đoán và điều trị của Bộ Y tế (PDF).
   - `data/raw/public_v1/bvrhm/`: 194 bài viết chuyên khoa từ Bệnh viện Răng Hàm Mặt (HTML).
2. **Làm sạch văn bản Markdown (`data/processed/internal_books_clean_md/`)**:
   - Trích xuất văn bản từ PDF, sửa lỗi OCR và tách thành 77 chương Markdown kèm `chapters_manifest.json` (`scripts/data_pipeline/ocr_internal_*.py`, `clean_internal_ocr.py`, `apply_*_fixes.py`).
3. **Xây dựng kho Parent-Child và Vector Index**:
   - **Kho nội bộ `internal_v4`** (`data/processed/internal_v4/corpus/`): 187 tài liệu, **839 parent** (trung vị 667 token), **2.102 child chunk** (tối đa 380 token, ~2,51 chunk/parent).
   - **Kho công khai `public_byt_v2`** (`data/processed/public_byt_v2/corpus/`): 3 tài liệu BYT, **442 parent** (trung vị 708 token), **1.201 child chunk** (tối đa 380 token).
   - **Vectorstore** (`data/vectorstore/e5_small_internal_v4/` và `e5_small_public_byt_v2/`): mã hóa bằng `intfloat/multilingual-e5-small` (384 chiều, chuẩn hóa L2) kèm SHA-256 kiểm tra dữ liệu nguồn (`scripts/data_pipeline/embed_v4_indexes.py`).

![Phân bố chủ đề kho dữ liệu](results/figures/corpus/topic_matrix_distribution.png)

## 3. Bộ dữ liệu và kết quả Fine-tune (`data/training/` & `results/figures/`)

Các tập dữ liệu fine-tune hoàn chỉnh lưu tại `data/training/` cùng script tạo dữ liệu và huấn luyện tại `scripts/training/`:

| Agent | Bộ dữ liệu (`data/training/`) | Quy mô | Phương pháp huấn luyện | Kết quả đánh giá chính |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | `a1_v5/` | 1.773 train, 59 val, 59 test v4, 109 test multi-turn v5 | QLoRA 4-bit NF4 (`r=16, alpha=32`, 3 epochs, `lr=1.5e-4`) trên `Qwen3-1.7B` | `val59`: 94,92% control exact; `test59_v4`: 96,61% control exact (macro F1 = 0,9573); `test_mt_v5`: **97,25%** control exact (106/109). |
| **A2** | `a2_v4/` | 2.400 train, 120 val (tối đa 6.144 token) | LoRA (`r=32, alpha=64`, 3 epochs, `lr=1e-4`) trên `Qwen3-4B` (giao thức `a2_thinking_v2`) | Trên 120 mẫu val (Epoch 3): **0** lỗi cắt cụt, **0** thiếu `<think>`, **0** sai trích dẫn, **0** rò rỉ nhãn `[Px]`, **0** lỗi ký tự ngoại lai, còn 2 câu khẳng định thiếu trích dẫn. |
| **A3** | `a3_v5/` | 2.500 train (`1.645` full, `404` partial, `451` insufficient; tối đa 3.944 token) | LoRA (`r=32, alpha=64`, 3 epochs, `lr=1.5e-4`, cosine) trên `Qwen3-4B` | Huấn luyện hoàn tất 939 steps (`train_loss = 0,3582`), tách bạch nguồn BYT và tóm tắt PubMed tiếng Việt. |
| **A4** | `a4_v2/` | 2.000 train, 200 val, 200 test (8 kịch bản xung đột / trùng lặp / phạm vi) | LoRA (`r=32, alpha=64`, 3 epochs, `lr=1.2e-4`, selective loss) trên `Qwen3-4B` | Trên cả `val200` và `test200`: `true_conflict_recall = 28/30` (93,3%), `scope_trap_false_conflict = 0/20` (0%), `paraphrase_dup_clean_i_only = 30/30` (100%), `bad_cites = 0/200`. |

Biểu đồ kết quả huấn luyện và đánh giá lưu tại `results/figures/`:
- `results/figures/a1/`: `a1_v5_eval_summary.png`, `01_training_loss.png`, `02_validation_progress.png`, `03_before_after.png`, `04_confusion_matrix.png`, `05_f1_by_decision.png`, `06_dataset_splits.png`.
- `results/figures/a2/`: `a2_v4_dataset_and_eval.png`, `01_loss.png`, `04_confusion_matrix.png`, `05_f1_by_decision.png`, `before_after.png`.
- `results/figures/a3/`: `a3_v5_dataset_distribution.png`, `01_loss.png`, `04_confusion_matrix.png`, `05_f1_by_decision.png`.
- `results/figures/a4/`: `a4_v2_dataset_and_eval.png`.
- `results/figures/model_comparison/`: so sánh các mô hình nền cho A1 và A2 (`Qwen3`, `MediPhi`, `MedScholar`, `VinaLLaMA`).

### Đánh giá End-to-End 30 hội thoại (98 lượt)

Toàn bộ luồng A1–A4 được chạy thử đầu-cuối trên bộ 30 hội thoại đa lượt (`scripts/evaluation/eval_30conv_suite.py`, 98 lượt hỏi đáp, kết quả lưu ở `results/e2e_30conv/`):

- Hoàn tất **98/98 lượt không lỗi kỹ thuật** (`0 errors`), gồm **96 lượt** `knowledge_result` và **2 lượt** `handoff` (tình huống yêu cầu kê đơn/can thiệp trực tiếp).
- Điểm trung bình (thang 1–5): Faithfulness **4,64**, Completeness **4,62**, Relevance **4,64**, Clarity **4,81** (`66` lượt *Good*, `22` lượt *Acceptable*, `10` lượt *Needs Fix*).
- Thời gian phản hồi trên GPU A100: trung vị **36,3 giây/lượt**, phân vị P90 **58,3 giây/lượt**.

![Kết quả đánh giá E2E 30 hội thoại](results/figures/e2e_30conv_summary.png)

## 4. Cấu trúc thư mục

```text
multi-agents-dental/
├── adapters/                     # LoRA adapter tốt nhất cho A1..A5 (quản lý bằng Git LFS)
│   ├── a1_qwen3_17b_v5/
│   ├── a2_qwen3_4b_v4/
│   ├── a3_qwen3_4b_v5/
│   ├── a4_qwen3_4b_v2/
│   └── a5_qwen2_vl_2b/
├── config/
│   ├── assistant_local.json      # Cấu hình model, đường dẫn adapter, ngưỡng RAG/reranker
│   └── dental_search_terms.json  # Từ điển đồng nghĩa nha khoa
├── data/
│   ├── cache/                    # Cache dịch tóm tắt PubMed Anh -> Việt
│   ├── processed/
│   │   ├── internal_books_clean_md/  # 77 chương Markdown sạch từ 6 giáo trình
│   │   ├── internal_v4/          # Corpus Parent-Child nội bộ (839 parents / 2.102 chunks)
│   │   └── public_byt_v2/        # Corpus Parent-Child BYT (442 parents / 1.201 chunks)
│   ├── raw/                      # Dữ liệu thô PDF/HTML (lưu trữ trên Google Drive)
│   ├── training/                 # Bộ dữ liệu train/val/test của A1 v5, A2 v4, A3 v5, A4 v2
│   └── vectorstore/              # Dense index (e5_small_internal_v4, e5_small_public_byt_v2)
├── results/
│   ├── e2e_30conv/               # Kết quả chạy & chấm điểm bộ đánh giá E2E 30 hội thoại
│   └── figures/                  # Biểu đồ A1-A4, tổng hợp E2E và ảnh giao diện web
├── scripts/
│   ├── data_pipeline/            # Script OCR, làm sạch Markdown, tách Parent-Child, embed index
│   ├── evaluation/               # Bộ câu hỏi và script đánh giá E2E 30 hội thoại (98 lượt)
│   ├── training/                 # Script tạo dataset & huấn luyện A1..A5
│   ├── download_base_models.py   # Tải các mô hình nền từ Hugging Face theo revision chuẩn
│   ├── run_web.py                # Web server cục bộ + worker suy luận CUDA
│   ├── integrated_worker.py      # Tiến trình GPU nạp mô hình nền + hoán đổi LoRA A1..A5
│   ├── qwen_worker.py            # Tiện ích xác thực adapter và sinh văn bản Qwen3
│   ├── modal_deploy_web.py       # Triển khai web + vLLM trên Modal (GPU A100-40GB)
│   └── check_assistant_pipeline.py
├── src/
│   ├── agents/                   # Cài đặt A1..A5 và hợp đồng dữ liệu (contracts)
│   ├── core/                     # Giao tiếp IPC với worker GPU
│   ├── graph/                    # Đồ thị LangGraph tầng trợ lý & tầng tri thức
│   ├── rag/                      # Hybrid retriever, reranker, Parent-Child, PubMed live
│   ├── retrieval/                # Dense index và bộ đánh giá xếp hạng
│   ├── training/                 # Tiện ích chuẩn hóa hội thoại, prompt, kiểm tra runtime
│   └── web/                      # Giao diện web (HTML/CSS/JS) hỗ trợ Markdown & lịch sử chat
├── tests/                        # Bộ kiểm thử đơn vị và tích hợp (20 file .py)
├── .env.example
├── .gitattributes
├── .gitignore
├── requirements.txt              # Gói Python cho web, LangGraph, CPU retrieval & xử lý dữ liệu
├── requirements-inference.txt    # Gói Python cho worker GPU (transformers, peft, bitsandbytes)
├── run.py
└── start.cmd
```

## 5. Hướng dẫn cài đặt và chạy

### 5.1. Clone repository (kèm Git LFS)

Các file adapter (`.safetensors`) được quản lý qua Git LFS:

```bash
git lfs install
git clone https://github.com/PTIT-DoAnTotNghiep-2026/multi-agents-dental.git
cd multi-agents-dental
git lfs pull
```

### 5.2. Tải mô hình nền từ Hugging Face

Repo không chứa trọng số mô hình nền. Chạy script dưới đây để tải đúng phiên bản (`revision`) về `data/models/`:

```bash
python scripts/download_base_models.py           # tải tất cả model bắt buộc và model dịch tùy chọn
python scripts/download_base_models.py --check   # kiểm tra trạng thái model cục bộ và SHA-256
```

Danh sách model khớp với `config/assistant_local.json`:
- `Qwen/Qwen3-1.7B` (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`): dùng cho A1
- `Qwen/Qwen3-4B` (revision `1cfa9a7208912126459214e8b04321603b3df60c`): dùng cho A2, A3, A4
- `Qwen/Qwen2-VL-2B-Instruct` (revision `895c3a49bc3fa70a340399125c650a463535e71c`): dùng cho A5
- `intfloat/multilingual-e5-small` và `BAAI/bge-reranker-v2-m3`: phục vụ truy xuất và rerank
- `facebook/nllb-200-distilled-600M` (tùy chọn): dịch truy vấn khi tìm PubMed

### 5.3. Cài đặt môi trường và chạy kiểm thử

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pytest -q
```

### 5.4. Chạy ứng dụng

- **Chạy cục bộ** (cần GPU CUDA và môi trường inference theo `requirements-inference.txt`, cấu hình đường dẫn Python worker trong `config/assistant_local.json`):

```bash
copy .env.example .env   # điền PUBMED_TRANSLATE_API_KEY nếu muốn dịch tự động PubMed live
python run.py
```

- **Triển khai serverless trên Modal (GPU A100-40GB)**:

```bash
modal deploy scripts/modal_deploy_web.py
```
