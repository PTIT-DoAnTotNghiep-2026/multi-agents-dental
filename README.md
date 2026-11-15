# Multi Agents Dental

Bản gọn để chạy hệ thống nha khoa gồm 5 agent và giao diện web cục bộ.

## Chạy trên máy hiện tại

Nhấp đúp `start.cmd`, hoặc chạy PowerShell:

```powershell
Set-Location 'D:\Project\DATN\multi-agents-dental'
& '..\.venv\Scripts\python.exe' -X utf8 run.py
```

Mở http://127.0.0.1:8000. Nếu web cũ đang chiếm cổng, đóng web cũ hoặc chạy `run.py --port 8001`.

Kiểm tra nhanh file, cấu hình và index:

```powershell
& '..\.venv\Scripts\python.exe' -X utf8 check.py
```

## Cấu trúc

```text
config/
  runtime.json           Thiết lập truy xuất và PubMed
  models.json            Đường dẫn model, adapter và checksum
  search_terms.json      Thuật ngữ dịch truy vấn
data/
  raw/                  Vị trí đặt tài liệu gốc
  processed/internal/   Corpus nội bộ đã xử lý
  processed/public/     Corpus Bộ Y tế đã xử lý
  training/             Vị trí đặt dữ liệu huấn luyện
  vectorstore/internal/ Vector và bản ghi truy xuất nội bộ
  vectorstore/public/   Vector và bản ghi truy xuất Bộ Y tế
adapters/
  supervisor/           A1
  internal/             A2
  public/               A3
  synthesis/            A4
  vision/               A5
src/
  agents/               Nhiệm vụ các agent
  inference/            Nạp model, chuyển adapter và worker GPU
  protocols/            Prompt, schema và định dạng dữ liệu
  retrieval/            BM25, embedding, RRF, reranker, PubMed
  workflows/            Luồng A1 → A2 → A3 → A4 và A1 → A5 → A1
  web/                  Server và giao diện
  application.py        Ghép các thành phần chạy ứng dụng
var/
  runtime/              Log worker mới
  uploads/              Ảnh tải lên
  sessions/             Kết quả hội thoại mới
run.py
start.cmd
check.py
```

## Model và môi trường

Năm adapter được lưu trong `adapters/`; trọng số adapter được quản lý bằng Git LFS. Model nền không được sao chép vào project. `config/models.json` tham chiếu model nền đang có ở project cũ; cần giữ chúng hoặc sửa đường dẫn khi di chuyển. Embedding E5 dùng cache Hugging Face đã có trên máy.

Khi clone repository, cần cài Git LFS và lấy trọng số adapter:

```shell
git lfs install
git lfs pull
```

Web/RAG dùng môi trường `D:\Project\DATN\.venv`; worker GPU dùng `D:\Project\DATN\.venv-a1`. Không cần cài lại để chạy trên máy này. Khi chuyển sang máy khác cần tạo môi trường Python 3.11, cài các dependency tương ứng, CUDA torch cho worker và sửa đường dẫn trong `config/models.json` cùng `start.cmd`.

A1, A2, A3 dùng chung nền Qwen3-1.7B và các adapter đang được dùng trong bản tích hợp. A4 dùng Qwen2.5-1.5B-Instruct; A5 dùng Qwen2-VL-2B-Instruct. GPU chỉ nạp một họ model tại một thời điểm.

## Phạm vi hiện tại

A2 chỉ dùng kho nội bộ. A3 tìm Bộ Y tế trước và tìm PubMed trực tiếp khi cần bổ sung; A3 không phê duyệt hay bác bỏ A2. A5 đọc ảnh thành chữ và trả về A1, không đưa ý kiến trực tiếp vào A4. Nếu tổng hợp A4 thêm ý hoặc sai nguồn thì giữ lại phần A2/A3 đã có.

Bản gọn giữ hành vi của bản đang chạy, gồm cả các hạn chế chất lượng đã phát hiện. Model có thể chọn thiếu ý hoặc nhầm thuật ngữ; đọc ảnh chưa ổn định. Nhánh dịch vụ chuyển người phụ trách vì chưa có dữ liệu phòng khám được duyệt.

Dữ liệu train, notebook, mã sinh dữ liệu, báo cáo và lịch sử thí nghiệm không thuộc bản chạy này. Các mã giao thức và metadata nguồn được giữ để tương thích adapter và kiểm tra index; tên thư mục không chia theo phiên bản thí nghiệm.
