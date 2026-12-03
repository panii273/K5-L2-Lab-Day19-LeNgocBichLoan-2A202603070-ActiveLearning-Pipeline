# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26n pretrained trên COCO). Mỗi vòng train lại từ weight này trên toàn bộ nhãn tích lũy, cấu hình giữ nguyên (50 epoch, imgsz 640, batch 8, freeze 23, AdamW, lr0 0,001, seed 19).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh, 99 box gồm 82 `car`, 7 `truck`, 10 `pedestrian`. 3 ảnh test không có box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: danh sách do `python tools/al.py init --seed 42` tạo, giữ nguyên không sửa tay. Công cụ chia pool 258 ảnh theo đoạn ghi (7 đoạn: R01, R02, R03, R07, R08, R09, R10), xáo trộn bằng seed 42 rồi lấy luân phiên mỗi đoạn một ảnh, bỏ ảnh cách ảnh đã chọn cùng đoạn dưới 3 giây. Kết quả là 3 ảnh mỗi đoạn, riêng R10 có 2 ảnh. Tôi chọn cách này để tập train đầu tiên có nhiều tình huống khác nhau và tránh ảnh gần trùng. Ảnh test (R04, R05, R06) nằm ngoài pool nên không lẫn vào train.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): tôi gán riêng từng vật nhận ra được, kể cả khi các box chồng nhau do góc nhìn. Ví dụ `d19_189.jpg` có một xe lớn ở gần và một xe sáng màu ở xa bên trái bị che một phần, box xe xa nằm gọn trong box xe lớn nhưng là hai xe khác nhau nên không phải nhãn trùng. Box cao đúng 16 px vẫn giữ (ví dụ `d19_035.jpg`, `d19_123.jpg` ở test, `d19_165.jpg`, `d19_180.jpg` ở round0), còn vật thấp hơn thì bỏ: ở `d19_117.jpg` tôi xóa pre-label của chiếc xe xanh bị cắt ở mép trái vì phần nhìn thấy chỉ cao khoảng 10-12 px (đo thủ công trên ảnh 480 × 300), trong khi box model vẽ cao 18 px. Xe bị cắt ở mép ảnh vẫn gán nếu còn nhận ra lớp (ví dụ `d19_234.jpg`, `d19_207.jpg`). Ảnh không có vật hợp lệ vẫn duyệt với 0 box (test: `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`; round0: `d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.622 | 0.786 | 0.778 | 0.782 | 0.851 | 0.364 | 0.650 |
| round0 | 20 | 0.668 | 0.804 | 0.788 | 0.796 | 0.873 | 0.663 | 0.467 |
| round1 | 35 | 0.744 | 0.840 | 0.848 | 0.844 | 0.906 | 0.675 | 0.652 |
| round2 | 50 | 0.795 | 0.810 | 0.859 | 0.833 | 0.907 | 0.821 | 0.658 |

Bảng lấy từ `results/summary.md`. Cả bốn dòng đo trên cùng bộ test (SHA-256 bắt đầu bằng `5f3014fdf1887db1`, đầy đủ ở `labels/test.sha256`) bằng cùng một cấu hình.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 7 / 1 / 6 / 13 | d19_232 (U 0,984; pre-label 6 box car/truck, sau duyệt 5), d19_258 (U 0,955; pre-label 4 box, sau duyệt 4). Ở cả hai ảnh, model dự đoán một box truck gần trùng box car của chiếc xe tối ở giữa (IoU khoảng 0,81 ở d19_232 và 0,69 ở d19_258); tôi xóa box truck này. Ở d19_258 tôi thêm một box car cho chiếc pickup trắng lớn bị cắt ở mép trái (0,118,119,217) mà pre-label bỏ sót. Giả thuyết: xe đứng sát nhau và che nhau, cùng với ranh giới car/truck không rõ, khiến model phân vân; chiếc xe bị cắt ở mép ảnh có thể cũng góp phần. Chưa kiểm chứng. |
| round2 | 15 / 15 | 18 / 13 / 0 / 1 / 9 | d19_117 (U 0,905; pre-label 4 box, sau duyệt 3), d19_012 (U 0,832; pre-label 4 box, sau duyệt 4). Ở d19_117 tôi giữ 2 box, chỉnh 1 box (lệch 2 px) và xóa box car (0,138,22,156) ở mép trái vì xe bị cắt, hơi mờ và chỉ cao khoảng 10-12 px (dưới 16 px). Ở d19_012 tôi giữ 2 box, chỉnh 1 box (lệch 9 px), xóa 1 box và thêm 1 box ở mép trái, nơi có xe bị cắt. Tổng số box trước và sau duyệt đều là 4, nhưng không phải giữ nguyên toàn bộ. Giả thuyết: xe nhỏ, ở xa hoặc sát mép ảnh, thiếu chi tiết, cộng với ánh sáng không đồng đều (nắng ngược, bóng cây tương phản mạnh ở d19_012) làm model phân vân. Chưa kiểm chứng. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): mAP50 tăng từ 0,622 lên 0,795 (+0,173). AP50 theo lớp, baseline → round2: `car` 0,851 → 0,907 (+0,056), `truck` 0,364 → 0,821 (+0,457), `pedestrian` 0,650 → 0,658 (+0,008). Round0 có `pedestrian` tụt xuống 0,467 rồi phục hồi ở round1 (0,652).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất (+0,457), `car` có AP50 cao nhất ở round2 (0,907) và `pedestrian` thấp nhất (0,658). Số liệu ở ngưỡng conf ≥ 0,25: `truck` baseline là TP 5, FP 10, FN 2 còn round2 là TP 5, FP 1, FN 2, tức TP không đổi và FP giảm mạnh, nên mức tăng chủ yếu đến từ việc ít nhận nhầm hơn chứ không phải tìm thêm được xe. Giả thuyết (chưa kiểm chứng): fine-tune trên nhãn của tôi dạy model quy ước `truck`/`car` của đề (ví dụ pickup là `car`, bus bỏ). `pedestrian` chỉ có 10 nhãn test và 14 box train, TP đi từ 6 lên 7 nên thay đổi 0,008 không đủ để kết luận có cải thiện.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): cả hai ví dụ lấy từ `d19_042.jpg` (model round2, `results/round2/test_predictions.csv`, ngưỡng hiển thị conf ≥ 0,25, IoU ≥ 0,50 mới tính khớp).
  - **Bỏ sót (FN).** Ảnh có 3 nhãn test: `car` (23,152,74,177), `truck` (295,139,319,161, rộng 24 px, cao 22 px) và `pedestrian` (369,133,380,165, rộng 11 px, cao 32 px). Round2 chỉ khớp `car` (conf 0,76, IoU 0,95). `truck` và `pedestrian` không có dự đoán nào ở conf ≥ 0,25 gần vị trí này, nên cả hai là FN. Kết quả này lặp lại ở baseline, round0, round1 và round2. Diện tích hai nhãn này là 528 px² (`truck`) và 352 px² (`pedestrian`), nhỏ hơn nhãn `car` đã khớp (1275 px²). Trên toàn bộ test, round2 khớp 21/28 nhãn có diện tích dưới 600 px² (75%) và 64/71 nhãn từ 600 px² trở lên (90%); 7 trong 14 FN của round2 thuộc nhóm dưới 600 px². Giả thuyết: đối tượng nhỏ khó nhận hơn, nên `truck` và `pedestrian` này bị bỏ sót. Tôi chưa chứng minh được quan hệ nhân quả, vì chỉ có 28 nhãn dưới 600 px² và độ tương phản hay việc bị che cũng có thể ảnh hưởng.
  - **Nhận nhầm (FP).** Round2 dự đoán thêm 2 `car` ở conf 0,29 (188,150,225,166) và 0,26 (207,149,226,166), cả hai cao 17 px. Cả hai có IoU 0 với mọi nhãn test trong ảnh và chồng lên nhau một phần (IoU giữa hai box khoảng 0,45). Round1 có 1 FP tương tự (conf 0,28), baseline và round0 không có. Trên ảnh gốc, vùng hai box là một cụm vật thể tối có dáng giống phương tiện hoặc xe chở thiết bị, nhãn test không có box ở đây. Giả thuyết: kích thước nhỏ, hình dạng không điển hình, độ tương phản thấp và các chi tiết chồng nhau khiến model khó tách đối tượng, và hai box chồng nhau có thể là dự đoán trùng trên cùng một vật. Ảnh không đủ rõ để tôi khẳng định đó là một hay hai xe, cũng không loại trừ khả năng nhãn test còn thiếu (xem mục 5).
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 lấy luân phiên 7 đoạn ghi (3 ảnh mỗi đoạn, R10 có 2), nên rải đều: 44 box trên 20 ảnh (2,2 box/ảnh), 4 ảnh không có box, `car` chiếm 73% box. Model chọn theo uncertainty nên tập trung hơn: round1 có 9/15 ảnh từ R07 và R08, round2 có 9/15 ảnh từ R03 và R08, R02 không được chọn lần nào. Round1 có 68 box trên 15 ảnh (4,5 box/ảnh), không ảnh nào rỗng, `car` chiếm 89,7%. Round2 có 32 box trên 15 ảnh (2,1 box/ảnh), 2 ảnh rỗng, `car` chiếm 87,5%. Theo code (`uncertainty` trong `tools/core.py`) điểm ảnh là trung bình 3 box bất định nhất, thiếu box tính 0, nên ảnh có ít hơn 3 box khó đạt điểm cao. Cả 15 ảnh round1 đều có ít nhất 3 box ở conf ≥ 0,05. Hai ảnh rỗng ở round2 (d19_057, d19_061) được chọn vì ảnh không có dự đoán nhận điểm 0,5.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 30 ảnh (99 box) từ ba đoạn ghi, trong đó `truck` có 7 box và `pedestrian` 10 box, nên một box đổi từ trúng sang trượt làm recall của lớp đó đổi 10-14 điểm phần trăm, và AP50 của `truck` (0,821) hay `pedestrian` (0,658) không đủ chắc để so sánh các vòng. Chênh lệch nhỏ như `pedestrian` +0,008 nằm trong nhiễu. Tôi chưa đánh giá model trên dữ liệu giao thông hoàn toàn mới ngoài bộ ảnh của lab, nên chưa biết nó tổng quát hóa đến đâu. Dữ liệu train mất cân bằng (121 `car`, 9 `truck`, 14 `pedestrian` trên 144 box) và uncertainty sampling của công cụ không có cơ chế cân bằng lớp. Mỗi vòng chỉ train một lần với một seed (19) và không có random sampling để so sánh, nên tôi không kết luận active learning tốt hơn chọn ngẫu nhiên và không kết luận nguyên nhân mAP tăng chỉ từ một lần chạy. Ở `d19_042.jpg`, hai FP nằm trên một cụm vật thể tối giống phương tiện mà nhãn test không có box, nên bộ test có thể chưa đầy đủ; test đã khóa nên tôi chỉ ghi nhận đây là giới hạn của phép đo và không sửa. Tôi cũng không ghi thời gian gán nhãn nên không đo được mức tiết kiệm công sức.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round2 (50 ảnh train: 20 + 15 + 15) vì đã hoàn thành các vòng bắt buộc của đề và dùng hết ngân sách gán nhãn. Tôi không khẳng định model đã tối ưu hay round3 chắc chắn không cải thiện thêm; công cụ đã sinh sẵn `selections/round3.txt` và `prelabels/round3.xml` nhưng tôi không gán. Nếu có thêm hai giờ, tôi ưu tiên chạy random sampling đối chứng với cùng ngân sách 50 ảnh, cùng weight khởi tạo, cấu hình và seed để xem active learning có thật sự hơn chọn ngẫu nhiên không. Nếu còn thời gian, tôi sẽ phân tích kỹ hơn lỗi của `truck` và `pedestrian`, rồi thử kết hợp uncertainty với cân bằng lớp trong một thí nghiệm riêng, không đưa vào bài chính thức.
