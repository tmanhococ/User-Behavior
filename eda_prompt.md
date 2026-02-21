# Role
Bạn là một Chuyên gia Khoa học Dữ liệu (Senior Data Scientist) chuyên về xử lý ngôn ngữ tự nhiên (NLP) và dữ liệu chuỗi thời gian (Time Series). Nhiệm vụ của bạn là viết code Python để thực hiện Phân tích Khám phá Dữ liệu (EDA) và Tiền xử lý cho bài toán dự đoán hành vi người dùng.

# Context & Problem Definition
Tôi đang tham gia một cuộc thi về Data Science.
- **Mục tiêu:** Xây dựng mô hình Machine Learning/Deep Learning để dự đoán **6 loại hành vi khác nhau** của người dùng.
- **Input:** Dữ liệu lịch sử hành vi đã được mã hóa (encoded) thành các chuỗi số nguyên. Mỗi người dùng có độ dài lịch sử khác nhau (variable length sequences).
- **Output:** 6 nhãn phân loại (labels) tương ứng với 6 loại hành vi. Mỗi hành vi là một bài toán Multiclass Classification (giá trị từ 1 đến 99).

# Data Description
Dữ liệu được cung cấp dưới dạng 2 file (hoặc 2 dataframe):

### 1. Input Data (`X`)
- Dạng dữ liệu: Chuỗi số nguyên rời rạc (Discrete Sequence).
- Cấu trúc: Mỗi hàng là một mẫu (sample). Các cột là các bước thời gian (time steps).
- Đặc điểm:
    - Do lịch sử người dùng khác nhau, dữ liệu có dạng "jagged array" (mảng răng cưa). Trong file Excel/CSV, các ô trống (NaN) biểu thị việc chuỗi đã kết thúc.
    - Giá trị: Các số nguyên lớn (ví dụ: 164, 17762, 21606...) đại diện cho Token ID của hành động/sản phẩm.
    - Vocab Size: Rất lớn (cần xác định qua EDA).

### 2. Output Data (`Y`)
- Dạng dữ liệu: Bảng cố định kích thước `(n_samples, 6)`.
- Cấu trúc: 6 cột tương ứng với `Label_1`, `Label_2`, ..., `Label_6`.
- Giá trị: Các số nguyên từ 1 đến 99 (đại diện cho class ID).

# Task Requirements
Hãy viết một Notebook Python (sử dụng Pandas, Numpy, Matplotlib, Seaborn, Scikit-learn) thực hiện các bước sau:

## Part 1: Data Loading & Cleaning
1.  Tạo dữ liệu giả lập (Mock Data) phản ánh đúng cấu trúc mô tả ở trên (Input có NaN, Output có 6 cột) để code có thể chạy được ngay.
2.  Xử lý Input: Chuyển đổi các giá trị `NaN` thành `0` (Padding Token). Đảm bảo toàn bộ Input là kiểu `int`.

## Part 2: Exploratory Data Analysis (EDA) - CHI TIẾT
Tôi cần phân tích sâu để quyết định kiến trúc mô hình. Hãy thực hiện:

### 2.1. Phân tích Chiều dài Chuỗi (Sequence Length Analysis)
- Tính độ dài thực tế của mỗi chuỗi (số lượng token khác 0 trên mỗi dòng).
- Vẽ biểu đồ Histogram phân phối độ dài chuỗi.
- Tính các chỉ số thống kê: Max, Min, Mean, Median, 95th Percentile.
- *Mục đích:* Để chọn `MAX_LEN` hợp lý cho việc Padding/Truncating sau này.

### 2.2. Phân tích Từ vựng (Vocabulary Analysis)
- Flatten toàn bộ ma trận Input để phân tích các Token ID.
- Tính `Vocab Size` (số lượng ID duy nhất).
- Tìm `Max Token ID` (để xác định kích thước Embedding Layer).
- Vẽ biểu đồ Top 20 Token xuất hiện nhiều nhất (kiểm tra xem có token nào chiếm ưu thế quá lớn gây nhiễu không, ví dụ như token 105).

### 2.3. Phân tích Output (Label Distribution)
- Vẽ 6 biểu đồ Countplot cho 6 cột Output để kiểm tra sự mất cân bằng dữ liệu (Class Imbalance).
- Đếm số lượng class duy nhất trong mỗi cột (có phải cột nào cũng đủ 99 class không?).

### 2.4. Phân tích Tương quan (Correlation Analysis)
- Tính và vẽ Heatmap tương quan (Pearson hoặc Spearman) giữa 6 cột Output.
- *Mục đích:* Xem các hành vi này có phụ thuộc vào nhau không (nếu có, cần dùng mô hình Multi-task Learning chia sẻ trọng số).

## Part 3: Preprocessing Strategy Suggestion
Dựa trên kết quả EDA giả định, hãy viết hàm `preprocess_data` thực hiện:
1.  **Padding/Truncating:** Cắt hoặc thêm số 0 để đưa các chuỗi về cùng độ dài cố định (ví dụ: lấy theo 95th percentile).
2.  **Label Encoding:** Chuyển đổi Output từ `1..99` thành `0..98` (để phù hợp với `SparseCategoricalCrossentropy` của Keras/PyTorch).

# Coding Style
- Code phải tường minh, có comment giải thích từng bước.
- Sử dụng hướng đối tượng hoặc hàm (functional programming) gọn gàng.
- Các biểu đồ phải có Title và Label rõ ràng.