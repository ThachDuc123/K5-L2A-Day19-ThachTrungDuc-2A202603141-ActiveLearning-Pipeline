# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (cấu hình cố định cho mọi vòng: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test từ 3 đoạn ghi (`R04`: 10, `R05`: 10, `R06`: 10), tổng 98 box gồm `car`: 84, `truck`: 6, `pedestrian`: 8. Có 4 ảnh không có vật đạt ngưỡng 16 px (`d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên phân tầng 20 ảnh trải đều cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Giữ nguyên danh sách gợi ý nhằm đảm bảo tập huấn luyện ban đầu đa dạng về ánh sáng, góc nhìn và mật độ phương tiện.
- **Quy ước tôi tự thêm khi gán nhãn**:
  - Loại bỏ hoàn toàn phần nắp capo và bóng phản chiếu trên kính lái của xe ghi hình ở dải đáy ảnh (`d19_042.jpg`, `d19_111.jpg`, `d19_160.jpg`, `d19_174.jpg`, `d19_253.jpg`, `d19_272.jpg`, `d19_008.jpg`).
  - Rơ-moóc khung lưới che khuất hoàn toàn xe kéo phía trước (`d19_007.jpg`, `d19_047.jpg`, `d19_029.jpg`, `d19_119.jpg`) và rơ-moóc bảng mũi tên thi công (`d19_137.jpg`) không gán vì không thấy đủ xe kéo để nhận diện lớp.
  - Xe điện/xe golf khung hở hoặc rơ-moóc nhỏ giữa đường (`d19_167.jpg`, `d19_286.jpg`) không gán theo quy định loại trừ xe golf và rơ-moóc.
  - Pickup thùng chuẩn kể cả khi có giá khung kim loại (`d19_037.jpg`, `d19_220.jpg`, `d19_029.jpg`, `d19_188.jpg`, `d19_286.jpg`) gán `car`; chỉ pickup lắp thùng kín/hộp dụng cụ chuyên dụng cao hơn cabin (`d19_070.jpg`, `d19_173.jpg`, `d19_272.jpg`) và van giao hàng thân kín không cửa kính bên (`d19_008.jpg`) mới gán `truck`.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.702 | 0.790 | 0.806 | 0.798 | 0.899 | 0.425 | 0.783 |
| round0 | 20 | 0.809 | 0.794 | 0.867 | 0.829 | 0.928 | 0.796 | 0.703 |
| round1 | 35 | 0.813 | 0.804 | 0.878 | 0.839 | 0.943 | 0.735 | 0.762 |
| round2 | 50 | 0.862 | 0.784 | 0.888 | 0.833 | 0.931 | 0.850 | 0.806 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 8 / 53 / 2 / 7 / 17 | `d19_177.jpg` (uncertainty 0,9588): dãy xe đỗ chồng lên nhau dưới bóng cây ngược sáng làm model khó tách ranh giới từng xe; `d19_153.jpg` (0,9193): ngã tư nhiều xe xếp hàng kèm người đi bộ đứng sát cột đèn giao thông. |
| round2 | 15 / 15 | 9 / 17 / 1 / 4 / 8 | `d19_167.jpg` (0,7132) và `d19_286.jpg` (0,7004): có xe điện/rơ-moóc khung hở giữa đường dễ nhầm giữa `car` và `truck`, cùng xe bán tải và người đi bộ dưới bóng cây râm đậm; `d19_088.jpg` (0,6597): nhiều xe ở xa sát ngưỡng 16 px và người đi bộ nhỏ ở góc ngã tư. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: So với `baseline` (mAP50 `0.702`, Precision `0.790`, Recall `0.806`, F1 `0.798`), mô hình `round2` (50 ảnh) tăng mAP50 thêm `+0.160` lên `0.862`, Recall tăng đều qua từng vòng từ `0.806 → 0.867 → 0.878 → 0.888`, F1 tăng từ `0.798` lên `0.833`, trong khi Precision dao động nhẹ (`0.790 → 0.784`). Cả ba lớp đều vượt baseline ở vòng cuối: `car` (`0.899 → 0.931`, `+0.032`), `truck` (`0.425 → 0.850`, `+0.425`), và `pedestrian` (`0.783 → 0.806`, `+0.023`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**:
  - **Cải thiện nhiều nhất**: `truck` tăng mạnh nhất từ `0.425` lên `0.850` (`+0.425`, ở `round2` đạt TP = 6/6, FN = 0). Nguyên nhân là trọng số COCO gốc gán cả xe bán tải, xe buýt và rơ-moóc vào `truck` (gây 10 FP trên chỉ 6 GT ở baseline). Khi huấn luyện theo đúng guideline của lab (pickup → `car`, loại bus và rơ-moóc), đầu phân loại học lại đúng định nghĩa lớp `truck`.
  - **Kém nhất ở `round2`**: `pedestrian` (`0.806`, tăng `+0.023` so với baseline; từng giảm xuống `0.703` ở `round0` trước khi hồi phục qua `round1` `0.762` và `round2` `0.806`). Nguyên nhân là lớp `pedestrian` có rất ít mẫu huấn luyện (tổng cộng chỉ 8 box trong toàn bộ 50 ảnh train: 4 ở `round0`, 2 ở `round1`, 2 ở `round2`), nên dễ biến động mạnh khi fine-tune và chỉ phục hồi khi active learning bổ sung thêm ảnh có người đi bộ.
- **Lỗi theo ID ảnh** (đánh giá trên `round2`, ngưỡng `conf >= 0,25`, `IoU = 0,50`):
  - **Ví dụ bỏ sót (FN)**: Trong `d19_266.jpg`, model bỏ sót 1 `pedestrian` tại `[278, 145, 299, 190]` (cao 44 px). Giả thuyết: người này đang cúi gập người vào cốp xe mở màu tối (tư thế không thẳng đứng, độ tương phản thấp với thân xe phía sau), trong khi model vẫn nhận ra 2 người đứng thẳng ngay bên cạnh. Tương tự ở `d19_042.jpg`, model bỏ sót 1 `pedestrian` mảnh sát biển báo (`[369, 132, 380, 165]`) và 1 `car` nhỏ gần ngưỡng 16 px (`h = 17 px`).
  - **Ví dụ nhận nhầm (FP)**: Trong `d19_037.jpg`, model dự đoán `truck` (`conf = 0.822`) tại `[168, 125, 404, 214]` trùng với nhãn thật `car` (`IoU = 0.88`). Giả thuyết: chiếc pickup trắng chụp ngang toàn thân có lắp giá khung đen phía sau thùng rất giống dáng xe tải nhỏ, trong khi số mẫu pickup chụp ngang trong 50 ảnh train còn ít nên model vẫn chịu ảnh hưởng mạnh từ đặc trưng COCO gốc. Ngoài ra, ở `d19_184.jpg`, model nhận nhầm đuôi xe buýt trắng bị cắt ở mép trái (`[0, 131, 25, 172]`) thành `truck` (`conf = 0.494`) do mảng thân hộp phẳng giống thùng xe tải.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**: Vòng 0 chọn phân tầng đều 7 đoạn ghi nên có nhiều khung cảnh thoáng, ít vật thể (4/20 ảnh trống, trung bình 2,1 box/ảnh). Ngược lại, active learning ở vòng 1 và vòng 2 dồn vào các đoạn ghi nhiều tình huống khó (`R03`, `R07`, `R08` chiếm 12/15 ảnh ở `round1` và 10/15 ảnh ở `round2`): dãy xe đỗ chồng nhau, ngược sáng, bóng râm đậm, rơ-moóc và xe bán tải dễ nhầm lớp. Mật độ vật thể ở `round1` tăng vọt lên 70 box/15 ảnh (4,7 box/ảnh). Sang `round2`, điểm bất định cao nhất giảm từ `0.9588` xuống `0.7132`, đồng thời số thao tác chỉnh/xóa pre-label giảm mạnh (từ 53 chỉnh / 17 xóa ở `round1` xuống còn 17 chỉnh / 8 xóa ở `round2`), chứng tỏ mô hình đã ổn định hơn đáng kể.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**: Số lượng nhãn ở hai lớp thiểu số rất nhỏ (`truck`: 6 box, `pedestrian`: 8 box), nên chỉ cần 1 thay đổi TP/FP/FN đơn lẻ cũng làm AP50 dao động khoảng 10–15 điểm phần trăm; vì vậy cần thận trọng khi diễn giải các biến động nhỏ giữa từng vòng. Ngoài ra, cả 3 đoạn ghi test (`R04`, `R05`, `R06`) đều là cảnh ban ngày thời tiết khô ráo ở khu đô thị/ngoại ô, chưa đánh giá được khả năng tổng quát hóa sang điều kiện ban đêm, trời mưa hoặc cao tốc.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**: Tôi dừng ở `round2` (tổng 50 ảnh train) vì đã hoàn thành đầy đủ chu trình baseline + 3 vòng huấn luyện với mức cải thiện rõ rệt (mAP50 đạt `0.862`, tăng `+0.160` so với baseline) và đảm bảo đủ thời gian kiểm tra chất lượng toàn bộ bài nộp. Nếu có thêm hai giờ, tôi sẽ: (1) soát nhãn và huấn luyện tiếp `round3` trên 15 ảnh model đã chọn sẵn trong `selections/round3.txt`; (2) thiết kế chiến lược lấy mẫu kết hợp độ bất định với ưu tiên lớp thiểu số (`pedestrian`, `truck`) để khắc phục mất cân bằng dữ liệu (hiện `car` chiếm ~80% số box train); (3) tách một tập validation nhỏ từ pool (tuyệt đối không chạm vào bộ test) để theo dõi hiện tượng overfit và chọn ngưỡng confidence phù hợp nhằm giảm FP cho `truck` và các vật bị cắt ở mép ảnh.
