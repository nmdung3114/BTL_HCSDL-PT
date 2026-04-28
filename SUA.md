Mục tiêu
Nâng cấp bộ máy phân tích âm thanh từ tiêu chuẩn cũ (MFCC) sang Bộ Đặc Trưng Vật Lý 26 Chiều (Custom Feature Vector) kết hợp 2 kỹ thuật học máy tiên tiến:

Min-Max Scaling: Triệt tiêu chênh lệch thang đo giữa các đặc trưng vật lý.
Feature Weighting: Đánh trọng số cao cho những đặc trưng cốt lõi quyết định nhận diện người nói và kìm hãm đặc trưng dễ bị nhiễu.
Đánh giá bài toán
Việc loại bỏ MFCC cho thấy sự am hiểu và can thiệp sâu vào bản chất âm thanh, thay vì phụ thuộc mô hình có sẵn. Nhưng nếu dùng 26 đặc trưng vật lý thô, việc phân lớp sẽ gặp 2 lỗi tử huyệt khi dùng Cosine Similarity:

Chênh lệch thang đo: Giá trị của Spectral Centroid (hàng ngàn Hz) sẽ nuốt chửng ZCR (hàng thập phân cực nhỏ). Xử lý bằng Min-Max Scaling.
Nhiễu cấu hình vật lý: Giá trị độ lớn giọng nói (RMS Energy) chỉ phản ánh cách đặt micro và âm lượng thu, nhưng lại đi phá đám Cosine Similarity gây lệch hướng nhận diện người. Xử lý bằng Weighted Cosine Similarity (phân bổ trọng số tầm quan trọng).
Proposed Changes
Chúng ta sẽ chỉnh sửa các file sau đây:

Core Files
[MODIFY] build_database.py
Đổi hằng số EMBED_DIM từ 25 thành 26.
Đổi hàm trích xuất để dùng librosa lấy đủ 26 thông số vật lý (thay cho MFCC):
Vocal Tract Shape (14D): Spectral Contrast (Mean, Std của 7 dải).
Voice Pitch (2D): F0 / Pitch (Mean, Std).
Timbre (6D): Spectral Centroid, Bandwidth, Rolloff (Mỗi cái Mean, Std).
Noise/Texture (2D): Zero Crossing Rate (Mean, Std).
Energy (2D): RMS Energy (Mean, Std).
Quy trình nạp CSDL mới (Cốt lõi):
Trích xuất đặc trưng: Duyệt 500 file Audio $\rightarrow$ Trích ra 500 vector 26D thô (Lưu vào RAM).
Tính toán khoảng: Áp dụng toán học tìm dải Max và Min cho toàn bộ 26 trục $\rightarrow$ Xuất ra scaler_config.json.
Chuẩn hóa: Duyệt mảng $\rightarrow$ Áp dụng (val - Min) / (Max - Min) để ép toàn bộ số liệu về khoảng [0, 1].
Gắn Trọng số: Nhân Vector vừa chuẩn hóa với hệ số Weight (ví dụ x1.2 cho Contrast, x0.1 cho Energy).
Insert Database: Đẩy mảng Vector 26D hoàn hảo này thẳng vào ChromaDB bằng lệnh collection.add().
[MODIFY] search_engine.py
Đồng bộ hàm trích 26 thông số mảng 26 chiều với build_database.py.
Tải file scaler_config.json để lấy các hằng số.
Vận hành quy trình truy vấn chuỗi: Trích xuất file người dùng $\rightarrow$ Chuẩn hóa Min-Max $\rightarrow$ Phóng Trọng số Weight $\rightarrow$ Truy vấn ChromaDB.
Sửa lại khối hàm in kết quả CLI: In các Metadata gốc (ZCR, Centroid, Pitch...) trên màn hình để thuận tiện theo dõi.
Documentation Files
[MODIFY] TAILIEU.md
Chỉnh sửa lại toàn văn "Giai đoạn 2" & "Giai đoạn 4": Bỏ các khái niệm về MFCC, bổ sung chi tiết sự xuất hiện của cấu trúc Khối Chuẩn Hóa và Trọng Số. Rất cần viết sâu về lý do chọn giải pháp Scaling và Weighting để giải trình lập luận trong báo cáo.
Bảng Hệ số Trọng lượng (Weight Matrix):
TIP

Việc lập bảng Trọng số này làm luận điểm bảo vệ của bạn vững chắc như bàn thạch khi giảng viên hỏi "Tại sao lại chọn các đặc trưng này".

Nhóm Đặc Trưng	Số chiều	Biến thiên	Hệ Số (Weight)	Lập luận bảo vệ
Spectral Contrast	14	Thấp	x 1.2	Bản đồ vật lý của cấu trúc vòm họng. Đại diện đỉnh cao tính độc bản $\rightarrow$ Thưởng trọng số lớn.
Pitch (F0)	2	Vừa	x 1.0	Tần số dây thanh quản cơ sở, đặc tính cố hữu của giọng nam $\rightarrow$ Trọng số tiêu chuẩn.
Centroid & Bwd & Rolloff	6	Vừa	x 0.8	Đo độ sáng tối. Vẫn đại diện cho âm sắc nhưng dễ bị ảnh hưởng bởi môi trường thu $\rightarrow$ Giảm nhẹ trọng số.
ZCR	2	Cao	x 0.5	Âm gió, tiếng xì xì bật ra. Bị phụ thuộc nặng vào từ ngữ đang phát âm (Âm "x", "s") $\rightarrow$ Giảm sâu, chỉ coi là dữ liệu phụ trợ.
RMS Energy	2	Rất cao	x 0.1	Đóng vai trò là cường độ lớn/nhỏ của mic phát âm, gần như không ảnh hưởng tới chất giọng $\rightarrow$ Đạp trọng số gần bằng 0 để triệt tiêu nhiễu.
Open Questions
IMPORTANT

Do có thiết lập Min-Max, code sẽ lấy 1 cụm RAM tạm để lưu trữ toàn bộ đặc trưng của 500 audio trước rồi đi tìm Max/Min (thay vì làm từng cục lẻ như cũ). Kích thước bộ nhớ chỉ chiếm vài Megabytes (Rất rất nhẹ), nhưng đây là thay đổi nhỏ trong cơ chế code. Bạn có confirm luôn để mình bắt đầu sửa các file nguồn không?