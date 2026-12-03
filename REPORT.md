# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

Bộ test gồm 30 ảnh từ ba đoạn ghi, với 77 box `car`, 8 box `truck` và 9 box `pedestrian`. Nhãn test được chốt ở commit `ca08e26` trước lần đo baseline. Vòng 0 dùng nguyên 20 ảnh do `al.py init --seed 42` chọn để trải đều các đoạn ghi. Tập đầu gồm 32 box xe con, 5 box xe tải và 5 box người đi bộ.

Quá trình gán và soát nhãn có trợ giúp của AI trên ảnh gốc. Mọi vòng áp dụng cùng ngưỡng chiều cao 16 px và cùng quy ước lớp. Ví dụ, pickup đang kéo rơ-moóc trong ảnh test `d19_037` được gán là `car`, box dừng ở phần xe kéo. Với `d19_286` ở pool, phần khung rơ-moóc nhìn từ sau bị loại khi soát nhãn gợi ý. Chưa có người thứ hai kiểm định các box.

Mỗi vòng khởi tạo từ cùng weight COCO `yolo26n.pt`, huấn luyện lại trên toàn bộ nhãn đã duyệt bằng `tools/train.py` trên CPU của laptop. Cấu hình giữ nguyên 50 epoch, kích thước đầu vào 640, batch 8, `freeze=23`, seed huấn luyện 19 và Ultralytics 8.4.215.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.715 | 0.765 | 0.798 | 0.781 | 0.847 | 0.400 | 0.897 |
| round0 | 20 | 0.858 | 0.848 | 0.830 | 0.839 | 0.894 | 0.702 | 0.978 |
| round1 | 35 | 0.787 | 0.835 | 0.862 | 0.848 | 0.900 | 0.472 | 0.989 |
| round2 | 50 | 0.886 | 0.832 | 0.894 | 0.862 | 0.914 | 0.793 | 0.950 |

## 3. Từng vòng active learning

| Vòng | Đã duyệt / được chọn | Box giữ / chỉnh cạnh / đổi lớp / thêm / xóa | Ảnh tiêu biểu |
|---|---:|---|---|
| round1 | 15/15 | 59 / 4 / 0 / 6 / 7 | `d19_093`, điểm bất định 0,7411. Xe buýt nhìn từ sau có thân cao và vuông giống xe tải. Box gợi ý trên xe buýt được xóa theo quy ước lớp. |
| round2 | 15/15 | 32 / 1 / 1 / 6 / 6 | `d19_133`, điểm bất định 0,5229. Có hai box gợi ý trên xe con nhưng xe tải nhìn từ sau, nằm trong bóng râm, bị bỏ sót. Rà toàn ảnh giúp bổ sung box xe tải. |

Điểm bất định tính cho cả ảnh. Việc mô tả vật khó nhìn là giả thuyết từ ảnh và các box gợi ý. Điểm ảnh không chỉ ra vật nào gây ra toàn bộ độ bất định. Khác với 20 ảnh đầu được lấy trải đều theo đoạn ghi, hai lô sau ưu tiên dự đoán bất định và có thể chứa cả ảnh không có box gợi ý. Hai ảnh `d19_048` và `d19_061` ở vòng 2 đã được rà và giữ 0 box.

## 4. Phân tích

Từ baseline đến vòng 2, mAP50 tăng 0,171 trên cùng bộ test. Xe tải có mức tăng AP50 lớn nhất, từ 0,400 lên 0,793, đồng thời vẫn là lớp có AP50 thấp nhất ở vòng cuối. Ở ngưỡng confidence 0,25, số box xe tải nhận nhầm giảm từ 10 xuống 2 và số phát hiện đúng tăng từ 5 lên 6. Rà các trường hợp xe buýt, pickup và xe tải trong pool có thể đã giúp phân biệt lớp. Với 8 xe tải trong test, một phát hiện đúng đã tương ứng 12,5 điểm phần trăm recall của lớp.

AP50 xe con tăng từ 0,847 lên 0,914. AP50 người đi bộ tăng ít nhất, từ 0,897 lên 0,950. Lớp này đã có điểm baseline cao. Ở ngưỡng 0,25, cả hai model đều phát hiện đúng 7/9 người, nhưng vòng 2 đã loại được một nhận nhầm của baseline. AP50 còn xét thứ tự dự đoán ở các ngưỡng confidence khác.

Diễn biến giữa các vòng cũng khác nhau. Từ vòng 0 sang vòng 1, recall chung tăng từ 0,830 lên 0,862 nhưng AP50 xe tải giảm từ 0,702 xuống 0,472, kéo mAP50 chung xuống. Hai vòng đều tìm đúng 5/8 xe tải ở ngưỡng 0,25. Vòng 1 có thêm một nhận nhầm xe tải, còn điểm AP50 phản ánh cả thứ tự xếp hạng dự đoán. Từ vòng 1 sang vòng 2, AP50 xe tải tăng lại trong khi AP50 người đi bộ giảm.

Hai ví dụ dưới đây đối chiếu `results/round2/test_predictions.csv` với nhãn đã chốt, ở confidence từ 0,25 và IoU 0,50.

- **Bỏ sót người ở d19_042.** Box test bên phải ảnh có tọa độ (370, 132)–(381, 163). Không có dự đoán người khớp. Người chỉ rộng 11 px, cạnh một thân cây tối màu. Nền và hình người có thể khó tách ở kích thước này.
- **Nhận nhầm xe tải ở d19_184.** Model gán `truck` với confidence 0,533 cho vùng (0, 131)–(26, 177). Vùng sát mép trái chỉ lộ một phần xe buýt, thuộc diện bỏ qua. Dáng thân cao và việc mất phần đầu xe có thể khiến model xếp nhầm lớp.

## 5. Giới hạn

Bộ test gồm 30 ảnh từ ba đoạn ghi. Các ảnh cùng đoạn có thể chia sẻ phông nền, ánh sáng và góc camera. Có 77 box xe con nhưng chỉ 8 xe tải và 9 người đi bộ. Điểm theo hai lớp hiếm vì vậy nhạy với từng box và với sai lệch khi gán nhãn. Kết quả cũng chưa tách được lợi ích của chiến lược chọn ảnh khỏi lợi ích đơn thuần của việc có thêm ảnh train.

Bài dừng sau hai vòng active learning bắt buộc, với 50 ảnh train riêng biệt. Model nộp là checkpoint vòng 2. Nếu có thêm hai giờ, ưu tiên cho một người thứ hai rà độc lập các nhãn train dễ nhầm, rồi làm một đối chứng chọn ngẫu nhiên cùng ngân sách 15 ảnh mỗi vòng. Giữ nguyên bộ test đã chốt khi so sánh.
