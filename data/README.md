# Dữ liệu

- `raw/`: vị trí đặt tài liệu gốc khi cần xử lý lại. Hiện là thư mục trống, tài liệu gốc vẫn nằm ở kho nguồn/Drive.
- `processed/internal/`: 2.743 chunk nội bộ, tài liệu đã xử lý và manifest.
- `processed/public/`: 1.738 chunk Bộ Y tế, tài liệu đã xử lý và manifest.
- `training/`: vị trí đặt dữ liệu huấn luyện khi cần; bản chạy này không sao chép lịch sử train.
- `vectorstore/internal/`, `vectorstore/public/`: index hiện dùng để chạy RAG.

PubMed được truy xuất trực tiếp khi nhận câu hỏi, không có corpus PubMed cố định trong bản chạy.
