Bài tập lớp hệ cơ sở dữ liệu đa phương tiện
đề bài:
Xây dựng hệ CSDL lưu trữ và tìm kiếm giọng nói đàn ông.
1.Hãy xây dựng/sưu tầm một bộ dữ liệu gồm ít nhất 500 files âm thanh về giọng nói đàn ông, các file có cùng độ dài (SV tùy chọn định dạng file âm thanh và độ dài của các files âm thanh).
2.Hãy xây dựng một bộ thuộc tính để nhận diện giọng nói đàn ông của các file âm thanh khác nhau từ bộ dữ liệu đã thu thập (bao gồm các thuộc tính thể hiện sự tương đồng giữa các giọng nói và sự khác biệt giữa các giọng nói). Trình bày cụ thể về lý do lựa chọn và các giá trị thông tin của các thuộc tính này.
3. Xây dựng hệ CSDL để lưu trữ các siêu dữ liệu và hỗ trợ tìm kiểm âm thanh dựa trên các siêu dữ liệu này.
4. Xây dựng hệ thống tìm kiếm âm thanh đàn ông với đầu vào là một file âm thanh mới của một người đàn ông nào đó (đối tượng đã có và không có trong dữ liệu), đầu ra là 5 files âm thanh giống nhất, xếp thứ tự giảm dần về độ tương đồng giọng nói với âm thanh đầu vào.
a.Trình bày sơ đồ khối của hệ thống và quy trình thực hiện yêu cầu của đề bài.
b.Trình bày các kết quả trung gian của quá trình tìm kiếm âm thanh trong hệ thống.
5.Demo hệ thống và đánh giá kết quả đã đạt được. 



đây là cấu trúc dự án của tôi :
BTL_HCSDLDPT/
│
├── dataset/                           # (BẠN TỰ ĐẶT VÀO) Dữ liệu ViSpeech tải về
│   ├── trainset/                      # Chứa hàng ngàn file gốc: ViSpeech_00001.mp3...
│   └── metadata/                      
│       └── trainset.csv               # File CSV chứa thông tin nhãn, giới tính, speaker
│
├── ViSpeech_500_Male_5s/              # (CODE TỰ SINH) Nơi lưu 500 file .wav sau khi chạy Giai đoạn 1
│
├── chroma_db/                         # (CODE TỰ SINH) Thư mục CSDL vật lý sau khi chạy Giai đoạn 3
│
├── static/                            # (BẮT BUỘC) Thư mục cho giao diện Web Giai đoạn 5
│   ├── style.css                      # Giao diện, màu sắc
│   └── script.js                      # Chức năng gửi/nhận file âm thanh
│
├── templates/                         # (BẮT BUỘC) Thư mục chứa HTML cho Flask
│   └── index.html                     # Giao diện chính của ứng dụng
│
├── build_dataset.py                   # Code Giai đoạn 1 (Lọc file & Chuẩn hóa 5s)
├── build_database.py                  # Code Giai đoạn 2 & 3 (Trích xuất MFCC & Nạp ChromaDB)
├── search_engine.py                   # Code Giai đoạn 4 (Thuật toán Cửa sổ trượt & Tìm kiếm)
├── app.py                             # Code Giai đoạn 5 (Khởi động Web Server Flask)
│
└── requirements.txt                   # Danh sách thư viện (pandas, librosa, chromadb, flask...)




đây là dataset tôi đã tải được được:ViSpeech
1. Dataset
The ViSpeech Dataset is a collection of unscripted audio recordings designed for the classification of gender and Vietnamese dialects. The dataset comprises 10,686 mp3 files, totaling slightly over 14 hours of speech data from 449 speakers representing both genders across the three primary Vietnamese dialects: Northern, Central, and Southern. It is divided into three subsets: a training set with clean recordings and two test sets—one with clean recordings and the other with ambient noise. Notably, the speakers in the training set are independent of those in the test sets.
The dataset is avaliable at:
https://drive.google.com/file/d/1-BbOHf42o6eBje2WqQiiRKMtNxmZiRf9/view?usp=sharing
Details:
The drive contains 3 folder: trainset, clean_testset and noise_testset. There is also a metadata folder including information related to the three sets. The information includes following fields:
audio: Audio data with a sampling rate of 44,100 Hz.
audio_name: The name of the audio file.
dialect: The dialect of the speaker.
gender: The gender of the speaker.
speaker: The speaker's identifier.
2. Training, Evaluating, Infering
Train
Requirements
Install the required packages: requirements.txt.
Data preparation
Download the datasets from the drive and place the folders trainset, clean_testset, and noise_testset inside the dataset directory. The text files in the dataset folder were used to generate the results reported in the paper. The trainset will be split into train.txt and validation.txt. Each text file contains two fields: audio path and numeric label. The gender and dialect information are encoded into numeric labels as follows, enabling training for both tasks without creating separate input files:
0: female_north
1: female_central
2: female_south
3: male_north
4: male_central
5: male_south
The gender label will derived using number // 3 (0: female, 1: male) while the dialect label will be derived using number % 3 (0: north, 1: central, 2: south).
Configuration and training
Modify config.yaml and run train.py
Evaluating and Infering
config_infer.yaml is used for both evaluation and inference


Giai đoạn 1: Xây dựng Bộ Dữ liệu (Dataset MVP)
Mục tiêu: Tạo ra một thư mục chứa đúng 500 file âm thanh thỏa mãn tuyệt đối luật chơi "cùng độ dài 5.0s" và chuẩn định dạng tín hiệu.
Phải làm (MVP):
Dùng file train.txt (hoặc metadata) của bộ ViSpeech lọc ra các dòng có nhãn là 3 (male_north), 4 (male_central), hoặc 5 (male_south).
Viết script Python tự động nhặt ra 500 file âm thanh .mp3 gốc của các nhãn này.
Tiền xử lý tín hiệu (Bắt buộc):
Dùng librosa.load(file_path, sr=16000) để tự động hạ tần số lấy mẫu (Downsample) từ 44.100 Hz của file gốc xuống chuẩn 16.000 Hz của thuật toán nhận diện.
Dùng numpy xử lý độ dài: Ép cắt/bù về chính xác 5.0 giây. (Thuật toán: Nếu ngắn hơn 5s thì bù khoảng lặng Zero-padding về cuối, dài hơn 5s thì cắt bỏ phần thừa).
Dùng thư viện soundfile (import soundfile as sf) để chuyển đổi và lưu xuất file từ chuẩn .mp3 sang chuẩn .wav, kênh Mono.
Giai đoạn 2: Trích xuất Đặc trưng (Feature Extraction MVP)
Mục tiêu: Chuyển đổi 500 file âm thanh gốc thành các con số toán học đặc trưng vật lý biểu diễn chính xác cấu tạo thanh quản, loại bỏ hoàn toàn hệ số MFCC mặc định để khẳng định hiểu biết sâu sắc về âm thanh học. Vector sinh ra là Vector Custom 26 chiều chứa các cặp thông số cốt lõi (Gồm bộ đôi Mean thể hiện Giá trị trung bình và Std thể hiện thói quen biến thiên):
- Spectral Contrast (Mean & Std của 7 dải, 14 chiều): Bản đồ biên độ tần số, phản ánh chính xác cấu trúc hình học của vòm miệng và thanh quản. Đây là đặc điểm "độc bản", khó thay đổi nhất của mỗi người.
- Pitch/F0 (Mean & Std, 2 chiều): Tần số cơ bản của dây thanh quản. Giọng nam sẽ dao động ở tần số thấp (85-180Hz), giữ vai trò như căn cước nền tảng.
- Timbre - Âm sắc (6 chiều): Gồm Spectral Centroid (Trọng tâm phân bố năng lượng - độ "sáng/trầm"), Spectral Bandwidth (Độ dang rộng - sự "dày/mỏng" của phổ), Spectral Rolloff (Sự tập trung năng lượng phía dưới). Giúp củng cố sắc thái giọng trong các điều kiện thu âm khác nhau.
- Zero Crossing Rate - ZCR (Mean & Std, 2 chiều): Đo mật độ cắt điểm 0, phản ánh thói quen đẩy hơi mạnh gây ra các âm gió, âm ma sát khi nói (như "s", "x"...).
- RMS Energy (Mean & Std, 2 chiều): Thể hiện cường độ, lực nhấn phát âm. Giá trị này biến thiên mạnh theo vị trí thu âm/micro.

Giai đoạn 3: Phân tích Dải, Chuẩn hóa và Đánh Trọng số cho CSDL (Vector Normalization & Weighting)
Mục tiêu: Cấu trúc lại cơ sở dữ liệu để loại bỏ tử huyệt "Chênh lệch thang đo" (Scale Disparity) gây ra sai số cho thuật toán đo khoảng cách hình học, đồng thời tích cực đánh trọng số độ quan trọng cho các đặc tính.
Quy trình thực thi xây CSDL:
1. Trích xuất đặc trưng thô: Duyệt 500 file Audio, trích ra 500 Vector thô 26D.
2. Thiết lập cấu hình chuẩn hóa (Scaler Config): Soi lại toàn bộ mảng dữ liệu để tìm ra các giá trị Cực Đại (Max) và Cực Tiểu (Min) của từng chiều. Lưu cấu hình đại số này ra file `scaler_config.json` để đồng bộ phục vụ giải mã Query ở Giai đoạn 4.
3. Chuẩn hóa Min-Max: Áp dụng phương trình `(Giá trị - Min) / (Max - Min)` để đưa kích thước mọi giá trị thô về thang đo phổ quát `0.0 - 1.0`. Nhờ vậy, Spectral Centroid 2000Hz không còn khả năng đè bẹp thông số ZCR siêu nhỏ 0.05.
4. Feature Weighting (Đánh Trọng Số): Áp định sự quan trọng bằng việc nhân Vector với ma trận trọng lượng sau:
   + Spectral Contrast (x1.2): Trọng điểm nhận diện cốt lõi vòm họng. (Thưởng trọng số)
   + Pitch (x1.0): Tiêu chuẩn căn cước cố định. (Giữ mức chuẩn)
   + Vùng Âm sắc (Centroid, Bandwidth, Rolloff) (x0.8): Phân biệt tốt nhưng hay bị ảnh hưởng bởi môi trường thu -> Giảm nhẹ sức nặng.
   + ZCR (x0.5): Mang nhiều yếu tố phát âm từ vựng.
   + RMS Energy (x0.1): Chịu ảnh hưởng hoàn toàn từ khoảng cách độ to thu âm -> Triệt tiêu trọng lượng để tránh nhiễu Cosine Similarity.
5. Nạp Database ChromaDB: Mỗi bản ghi gồm ID, Mảng Vector 26D (đã Min-Max và Weight) vào trường "embeddings", và Dữ liệu chỉ số gốc chưa qua xử lý vào trường "metadatas" để cho Mắt người đánh giá.

Giai đoạn 4: Động cơ Tìm kiếm Thông minh (Search Engine MVP)
Mục tiêu: Xử lý file truy vấn (Query) thực tế độ dài bất kỳ, quét CSDL nhanh chuẩn và không làm vỡ đặc thù tính toán CBAR.
Quy trình thực hiện:
1. Áp dụng kỹ thuật Cửa sổ trượt chồng lấp (Overlapping Sliding Window): Cửa sổ 5s, Bước trượt 2s cho file truy vấn linh hoạt.
2. Căn chỉnh Vector Khách: Khui file `scaler_config.json` nạp lại cấu hình không gian tỉ lệ, áp dụng y đúc phương trình Min-Max và Hệ số Weight lên các vùng Vector trích xuất của khách. Bắt buộc để đồng nhất với không gian Vector DB.
3. Thực thi Không Gian: Mang mảng Vector chuẩn hóa bắn thẳng vào lệnh thu hồi ChromaDB. Hệ thống tự so góc độ Cosine nhắm trực tiếp vào những đặc tính lõi cao (Contrast, Pitch) mà không bị nhiễu.
4. Top 5 Kết quả: Gộp điểm đánh bật trùng lặp. Đưa Top 5 Kết quả ra màn hình kèm 100% dữ liệu Metadata tự nhiên nguyên con cho hội đồng đối chiếu!

Giai đoạn 5: Demo & Đánh giá (Phiên bản Web App MVP) 
Mục tiêu: Trình diễn hệ thống như một sản phẩm thương mại thực tế với giao diện Web trực quan, thân thiện, gây ấn tượng mạnh với Hội đồng.
1. Xây dựng Giao diện người dùng (Frontend - Phần nhìn):
Công nghệ: Chỉ cần 3 file thuần túy index.html, style.css, và script.js (Tuyệt đối không dùng React/Vue cồng kềnh để giữ đúng tinh thần MVP).
Tính năng cốt lõi:
Thiết kế một khu vực Kéo - Thả (Drag & Drop) hoặc nút bấm để Upload file âm thanh truy vấn (.wav).
Một vùng hiển thị trạng thái (Loading state): "Đang trích xuất đặc trưng...", "Đang quét ChromaDB..."., cho phép có thể nghe file truy vấn ngay trên giao diện, có đặc trưng của file truy vấn cũng được in ra
Một vùng hiển thị Kết quả Top 5: Render bằng thẻ (Cards) hoặc Bảng, in to và rõ ràng: Tên file gốc, Điểm Cosine Similarity (Độ tương đồng), và các chỉ số Metadata (ZCR, Centroid,....) để đối chiếu bằng mắt thường., cho phép nghe các file đó trực tiếp
2. Xây dựng Máy chủ xử lý (Backend - Bộ não):
Công nghệ: Dùng thư viện Flask (Python) - chỉ mất khoảng 15 dòng code.
Nhiệm vụ:
Mở một cổng API (VD: POST /api/search).
Nhận file âm thanh từ HTML gửi lên.
Chuyển file đó cho động cơ Giai đoạn 4 (process_query) để cắt chunk và truy vấn ChromaDB.
Đóng gói mảng kết quả Top 5 thành chuỗi JSON và gửi ngược lại cho HTML hiển thị.
3. Phần Giải trình & Đánh giá (Dành cho Báo cáo):
Minh chứng vật lý: Mở thư mục project, bật DB Browser for SQLite, chụp ảnh màn hình bảng metadata của file chroma.sqlite3 để chứng minh DB đang chạy thật ngầm bên dưới Backend.
Chỉ số hiệu năng: Gắn thêm một đồng hồ bấm giờ (Timer) ngay trên giao diện HTML: Hiển thị dòng chữ màu xanh lá "Thời gian truy vấn: 45ms". Đây là chi tiết nhỏ nhưng "sát thương" cực cao để chứng minh tính hiệu quả của thuật toán Vector Indexing.
