# Multi Agents Dental

Multi Agents Dental là dự án hỗ trợ tra cứu và trả lời câu hỏi nha khoa bằng hệ thống nhiều agent. Người dùng đặt câu hỏi trên giao diện web; hệ thống tìm tài liệu nội bộ, bổ sung thông tin từ nguồn công khai rồi tổng hợp thành câu trả lời có trích dẫn. Với yêu cầu có ảnh, hệ thống có thêm nhánh đọc nội dung ảnh thành văn bản để tiếp tục xử lý.

Repository này chứa phần code dùng để chạy hệ thống hiện tại. Các script sinh dữ liệu, huấn luyện và lịch sử thử nghiệm được để riêng để việc đọc code và sửa luồng xử lý dễ hơn. Năm adapter đã được đưa vào repository; model nền vẫn lưu bên ngoài vì dung lượng lớn.

## Các agent trong hệ thống

| Agent | Công việc chính | Model nền | Thư mục adapter |
|---|---|---|---|
| A1 | Tiếp nhận câu hỏi, hiểu ngữ cảnh và chọn nhánh xử lý | Qwen3-1.7B | `adapters/supervisor/` |
| A2 | Tìm tài liệu nội bộ và trả lời kèm nguồn | Qwen3-1.7B | `adapters/internal/` |
| A3 | Bổ sung thông tin từ Bộ Y tế và PubMed | Qwen3-1.7B | `adapters/public/` |
| A4 | Tổng hợp nội dung của A2 và A3 | Qwen2.5-1.5B-Instruct | `adapters/synthesis/` |
| A5 | Đọc nội dung ảnh thành văn bản để gửi lại A1 | Qwen2-VL-2B-Instruct | `adapters/vision/` |

A1, A2 và A3 dùng chung một model nền Qwen3, mỗi tác vụ chuyển sang adapter tương ứng. Khi cần A4 hoặc A5, worker chuyển sang họ model đó. Cách chạy hiện tại chỉ giữ một họ model trên GPU tại một thời điểm để phù hợp với máy có ít VRAM.

## Luồng xử lý

### Câu hỏi bằng văn bản

```text
Người dùng → A1 → A2 → A3 → A4 → Trả lời kèm nguồn
```

A1 đọc câu hỏi cùng thông tin của các lượt trước. Nếu còn thiếu thông tin, A1 hỏi lại để người dùng bổ sung. Nếu yêu cầu nằm ngoài phạm vi hỗ trợ hoặc cần người phụ trách tiếp nhận, hệ thống trả phản hồi theo nhánh đó.

Với câu hỏi y khoa đủ rõ, A2 tìm trong kho nội bộ bằng BM25 và embedding, sau đó dùng RRF để gộp thứ hạng. Tối đa ba đoạn được đưa vào model để tạo câu trả lời. A2 chỉ dùng nguồn nội bộ và cần nêu rõ phần còn thiếu nếu tài liệu chưa trả lời được hết câu hỏi.

A3 nhận câu hỏi và câu trả lời A2 để tìm thêm thông tin có ích. A3 ưu tiên kho Bộ Y tế đã chuẩn bị sẵn. Khi bằng chứng này chưa đủ, hệ thống dịch truy vấn sang tiếng Anh, tìm bài báo trên PubMed và lấy tiêu đề cùng abstract. A3 đọc các nội dung đó để viết phần bổ sung bằng tiếng Việt, kèm nguồn công khai.

**A3 có nhiệm vụ bổ sung, không phê duyệt hay bác bỏ câu trả lời A2.** Nếu không tìm được ý mới, gặp lỗi mạng hoặc chưa đủ bằng chứng, A3 cần nêu rõ tình trạng đó. Câu trả lời A2 vẫn có thể được sử dụng.

A4 kết hợp hai phần để trình bày câu trả lời cuối. Ở bản hiện tại, việc tổng hợp được giới hạn ở chọn và sắp xếp nội dung đã có. Nếu A4 thêm ý khác đầu vào hoặc thay sai nguồn, ứng dụng giữ lại các phần A2/A3 thay vì dùng bản tổng hợp đó.

### Yêu cầu có ảnh

```text
Người dùng gửi ảnh → A1 → A5 đọc ảnh thành chữ → A1 xử lý tiếp
```

A5 trả nội dung đọc được về A1. Nếu yêu cầu chỉ là đọc chữ, kết quả có thể được trả ở đây. Nếu còn cần tra cứu kiến thức, A1 tiếp tục phân luồng với phần văn bản đã đọc. Kết quả A5 không chuyển trực tiếp vào A4 như một ý kiến tổng hợp riêng.

Nhánh ảnh hiện vẫn là phần thử nghiệm. Adapter ảnh được cung cấp thiên về mô tả lâm sàng, trong khi nhiệm vụ cần dùng ở đây là đọc nội dung. Khi adapter không xuất được chữ, hệ thống thử model nền để trích xuất; nếu vẫn không đọc được thì báo lỗi. Log ghi lại variant thực tế để phân biệt các lần gọi này.

## Dữ liệu và phần truy xuất

Hai kho cố định đang dùng có tổng cộng **4.481 chunk**:

| Kho | Nội dung | Tài liệu | Chunk |
|---|---|---:|---:|
| Nội bộ | Giáo trình cắn khớp, răng hàm mặt, chữa răng, nội nha, phẫu thuật miệng và bài viết bệnh viện được chọn | 187 | 2.743 |
| Công khai Bộ Y tế | Tài liệu thuộc các quyết định 3108/2015, 3634/2025 và 3635/2025 | 3 | 1.738 |

Các chunk trong hai kho đều được khai báo là tiếng Việt. PubMed được tìm trực tiếp khi nhận câu hỏi nên không nằm trong tổng số chunk cố định. Phần lấy từ PubMed hiện là tiêu đề và abstract, không phải toàn văn của mọi bài báo.

Phần embedding dùng multilingual E5. Kho công khai có thêm BGE reranker để chọn lại các đoạn phù hợp sau bước tìm ứng viên. Truy vấn tiếng Anh cho PubMed được tạo bằng NLLB kết hợp danh sách thuật ngữ nha khoa trong `config/search_terms.json`.

Mỗi kho đã xử lý có ba file:

- `documents.jsonl`: tài liệu cùng cấu trúc mục và thông tin nguồn.
- `chunks.jsonl`: các đoạn đã chia để phục vụ RAG.
- `manifest.json`: thông tin bộ dữ liệu và các giá trị kiểm tra.

Index tương ứng nằm trong `data/vectorstore/`, gồm `records.jsonl`, `vectors.npy` và `manifest.json`. Ứng dụng đối chiếu checksum giữa corpus và index trước khi sử dụng. Nếu thay corpus, cần tạo lại index tương ứng; chỉ sửa file JSON rồi chạy tiếp có thể làm kiểm tra khởi động thất bại.

Hai thư mục `data/raw/` và `data/training/` hiện được tạo sẵn nhưng chưa chứa các bộ tài liệu gốc hoặc dữ liệu huấn luyện. Những dữ liệu này vẫn được quản lý ở kho nguồn và nơi lưu trữ của nhóm.

## Cấu trúc repository

```text
multi-agents-dental/
├── adapters/
│   ├── supervisor/          Adapter A1
│   ├── internal/            Adapter A2
│   ├── public/              Adapter A3
│   ├── synthesis/           Adapter A4
│   └── vision/              Adapter A5
├── config/
│   ├── runtime.json         Cấu hình truy xuất và PubMed
│   ├── models.json          Model, adapter, đường dẫn và checksum
│   └── search_terms.json    Thuật ngữ dùng khi dịch truy vấn
├── data/
│   ├── raw/                 Vị trí dành cho tài liệu gốc
│   ├── processed/
│   │   ├── internal/        Corpus nội bộ
│   │   └── public/          Corpus Bộ Y tế
│   ├── training/            Vị trí dành cho dữ liệu huấn luyện
│   └── vectorstore/
│       ├── internal/        Index nội bộ
│       └── public/          Index Bộ Y tế
├── src/
│   ├── agents/              Xử lý nhiệm vụ của các agent
│   ├── inference/           Worker GPU, nạp model và chuyển adapter
│   ├── protocols/           Prompt, schema và định dạng đầu ra
│   ├── retrieval/           BM25, embedding, RRF, reranker và PubMed
│   ├── workflows/           Thứ tự chạy và điều kiện chuyển nhánh
│   ├── web/                 Server cùng giao diện HTML, CSS, JavaScript
│   ├── application.py       Ghép các thành phần của ứng dụng
│   ├── paths.py             Đường dẫn và tiện ích dùng chung
│   └── settings.py          Giá trị mặc định của phần truy xuất
├── tests/                   Kiểm thử luồng bằng dữ liệu mô phỏng
├── var/
│   ├── runtime/             Log worker
│   ├── uploads/             Ảnh tải lên
│   └── sessions/            Kết quả từng lượt hội thoại
├── check.py                 Kiểm tra file, cấu hình và index
├── run.py                   Khởi chạy web
├── start.cmd                Khởi chạy nhanh trên Windows
├── requirements.txt         Thư viện cho web và RAG trên CPU
└── requirements-inference.txt  Thư viện cho worker GPU
```

Nếu cần sửa cách agent trả lời, bắt đầu từ `src/agents/` và prompt trong `src/protocols/`. Nếu cần sửa cách tìm tài liệu, xem `src/retrieval/`. Luồng xử lý nằm ở `src/workflows/`, còn việc khởi tạo và nối các thành phần nằm trong `src/application.py`.

## Chạy trên máy phát triển hiện tại

Project đang dùng lại hai môi trường Python đã cài trong thư mục `DATN`:

| Môi trường | Mục đích |
|---|---|
| `D:\Project\DATN\.venv` | Web, điều phối và truy xuất trên CPU |
| `D:\Project\DATN\.venv-a1` | Worker chạy model bằng CUDA |

Trên máy này không cần tạo lại môi trường. Nhấp đúp `start.cmd`, hoặc chạy trong PowerShell:

```powershell
Set-Location 'D:\Project\DATN\multi-agents-dental'
& '..\.venv\Scripts\python.exe' -X utf8 run.py
```

Mở **http://127.0.0.1:8000** và chờ trạng thái model sẵn sàng. Lần khởi động cần thời gian nạp model, kiểm tra tài liệu và mở index. Việc trang web đã xuất hiện chưa có nghĩa model đã nạp xong.

Nếu cổng 8000 đang được ứng dụng khác sử dụng, đóng ứng dụng đó hoặc chọn cổng khác:

```powershell
& '..\.venv\Scripts\python.exe' -X utf8 run.py --port 8001
```

Khi đó mở http://127.0.0.1:8001. Nhấn `Ctrl+C` trong cửa sổ chạy server để dừng ứng dụng.

Model chạy trên máy. Hai kho đã có sẵn được truy xuất cục bộ; kết nối Internet được dùng khi A3 cần tìm PubMed. Nếu tìm trực tuyến thất bại, hệ thống ghi lỗi và tiếp tục theo phần thông tin còn sử dụng được.

## Chạy suy luận trên Modal Cloud GPU (Co-hosting 3 model cùng lúc)

Khi chạy cục bộ, GPU cá nhân thường chỉ đủ VRAM cho 1 họ model tại một thời điểm (phải nạp/xả khi chuyển đổi giữa A1-A3, A4, A5). Khi sử dụng **Modal Cloud GPU** (NVIDIA T4 16GB hoặc A10G 24GB):
- **Cả 3 họ model (Qwen3-1.7B, Qwen2.5-1.5B, Qwen2-VL-2B) và 5 adapter được nạp đồng thời vào VRAM** (~5,4 GB VRAM tổng cộng).
- Không còn độ trễ unload/reload model giữa các lượt xử lý; toàn bộ tác tử A1, A2, A3, A4, A5 phản hồi tức thì.
- Máy chạy web chỉ cần CPU để xử lý RAG và giao diện web, không cần GPU hay cài đặt CUDA cục bộ.

### 1. Triển khai Modal Worker lên Cloud GPU:

```bash
# Kiểm tra nhanh kết nối và nạp model trên Modal
modal run src/inference/modal_worker.py

# Hoặc triển khai worker cố định (Serverless GPU endpoint)
modal deploy src/inference/modal_worker.py
```

### 2. Khởi chạy Web kết nối Modal GPU:

```bash
# Thêm cờ --modal khi chạy web
python run.py --modal

# Hoặc cấu hình trong config/runtime.json: "inference_backend": "modal"
```

## Clone repository và chuẩn bị trên máy khác

Trọng số adapter được quản lý bằng **Git LFS**. Khi lấy repository về, cần có Git LFS và tải đủ các đối tượng LFS:

```shell
git lfs install
git clone https://github.com/PTIT-DoAnTotNghiep-2026/multi-agents-dental.git
cd multi-agents-dental
git lfs pull
```

File `adapter_model.safetensors` phải là trọng số thật. Nếu file chỉ có vài dòng bắt đầu bằng `version https://git-lfs.github.com/spec/v1`, đó mới là file con trỏ, chưa phải adapter có thể nạp.

**Clone code và adapter chưa đủ để chạy trên máy mới.** Model nền, embedding, reranker và model dịch chưa được đóng gói trong repository. Cần chuẩn bị đúng checkpoint và sửa các đường dẫn sau:

- `config/models.json`: Python của worker, model nền cho A1–A5 và model reranker. Các đường dẫn model nền hiện trỏ đến nơi lưu trong project cũ trên máy phát triển; adapter dùng đường dẫn tương đối trong project mới.
- `config/runtime.json`: `query_translation_dir` là nơi lưu model dịch NLLB.
- Cache Hugging Face: cần có đúng bản multilingual E5 mà index đang sử dụng.
- `start.cmd`: đường dẫn môi trường khởi chạy web trên Windows.

Project đang dùng Python 3.11 và tách môi trường web/RAG khỏi môi trường inference. Hai file requirements dành cho hai môi trường này; worker cần PyTorch có CUDA phù hợp. Bản hiện tại chưa có script tự động cài môi trường hoặc tải toàn bộ model cho máy mới.

Một số model được kiểm tra bằng `download_manifest.json` nằm cùng thư mục model. Khi chuyển tài nguyên từ máy phát triển, cần giữ cả tokenizer, cấu hình và manifest đi kèm, không chỉ chép riêng trọng số.

## Cấu hình và theo dõi một lượt xử lý

`config/models.json` chứa lựa chọn model và adapter. Khi đổi adapter, cần cập nhật cả đường dẫn và checksum trong mục `assets`. Checkpoint được ghi cụ thể để tránh nạp nhầm model khác với model đã dùng khi fine-tune.

`config/runtime.json` điều chỉnh phần truy xuất. Các giá trị chính đang dùng:

| Thiết lập | Giá trị | Ý nghĩa |
|---|---:|---|
| `candidate_k` | 30 | Ứng viên mỗi nhánh truy xuất nội bộ trước khi gộp thứ hạng |
| `public_candidate_k` | 8 | Ứng viên Bộ Y tế đưa qua reranker |
| `pubmed_live.max_candidates` | 5 | Giới hạn ứng viên bài báo của phần tìm PubMed |
| `pubmed_live.timeout_seconds` | 12 | Ngân sách thời gian gọi nguồn trực tuyến, không phải thời gian cho toàn câu trả lời |

A2 lấy tối đa ba đoạn nội bộ. A3 cũng giới hạn ngữ cảnh công khai để tránh đưa quá nhiều đoạn vào model nhỏ. Tăng số đoạn không bảo đảm câu trả lời tốt hơn và thường làm xử lý lâu hơn.

Để xem một câu trả lời được tạo ra như thế nào, mở phần chi tiết trên web hoặc đọc file trong `var/sessions/`. Kết quả lưu có quyết định phân luồng, các đoạn tìm được, đầu ra A2, phần bổ sung A3, kết quả tổng hợp và thời gian từng bước. Log worker nằm trong `var/runtime/qwen_worker.log`.

Các file sinh ra trong `var/` không được đưa lên Git, trừ file giữ chỗ cho thư mục.

## Kiểm tra nhanh và xử lý lỗi

Kiểm tra cấu hình và dữ liệu:

```powershell
& '..\.venv\Scripts\python.exe' -X utf8 check.py
```

Lệnh này kiểm tra import, checksum corpus/index, đường dẫn model nền và checksum năm adapter. Nó không chạy suy luận, không gọi PubMed và không đánh giá độ đúng của câu trả lời.

Chạy các kiểm thử luồng hiện có:

```powershell
& '..\.venv\Scripts\python.exe' -X utf8 -m pytest tests -q
```

Các kiểm thử này dùng dữ liệu và phản hồi mô phỏng, không thay thế việc đánh giá model thật.

| Hiện tượng | Chỗ nên kiểm tra |
|---|---|
| Không tìm thấy Python hoặc model | Đường dẫn trong `start.cmd`, `config/models.json` và `config/runtime.json` |
| Adapter rất nhỏ hoặc không nạp được | Đã chạy `git lfs pull` và lấy đủ trọng số hay chưa |
| Sai checksum corpus/index | Corpus có bị sửa sau khi tạo index hoặc file tải về có bị thay đổi hay không |
| Web mở được nhưng nạp model báo lỗi | `var/runtime/qwen_worker.log` và đường dẫn tài nguyên |
| A3 không tìm được nguồn trực tuyến | Trace PubMed: bản dịch truy vấn, kết quả tìm và lỗi mạng nếu có |
| Trả lời chậm | Thời gian từng bước, nhất là lúc chuyển họ model và tổng hợp |

## Những phần còn hạn chế

Hệ thống đã nối được luồng xử lý nhưng chất lượng giữa các bước chưa đồng đều. Các lượt thử vẫn có trường hợp A2/A3 chọn thiếu ý, lấy sai khía cạnh hoặc hiểu nhầm thuật ngữ từ abstract tiếng Anh. A3 cũng có thể lặp ý A2 thay vì bổ sung nội dung mới.

Adapter tổng hợp chưa luôn giữ đúng nội dung và nguồn, nên ứng dụng giữ lại phần A2/A3 khi đầu ra A4 không phù hợp. 

Nhánh đọc ảnh chưa ổn định, kể cả khi thử model nền để đọc chữ. Nhánh dịch vụ phòng khám chưa có dữ liệu được duyệt, nên yêu cầu về giá, lịch hoặc thông tin thực tế cần được người phụ trách tiếp nhận.

