# Báo cáo Day 18

Mã số: 2A202603162
Link fork GitHub: https://github.com/MinhHuyStrore/K5-L2-Lab-Day18-DangMinhHuy-2A202603162-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, Accelerator GPU T4 x2 (mỗi lượt 400 bước, imgsz 480, freeze 10, seed 0)

## 1. Dữ liệu và rà nhãn

Lệnh `labels` in ra: tập test 103 car và 32 person, so với nhãn gán sẵn là giữ nguyên 134, chỉnh 0, thêm 1, xóa 9; tập train 135 car và 12 person, giữ nguyên 144, chỉnh 2, thêm 1, xóa 31. Lỗi lớn nhất của YOLO26x trên tập train là nó gán nhầm chính phần ca pô và vệt phản chiếu dưới đáy khung hình thành `car`: khoảng 25 box ngang hơn 200 pixel nhưng cao chỉ chừng 30 pixel nằm ở dải y 266 tới 300, em xóa hết ở các ảnh r045, r047, r049, r050, r053, r054, r056, r058, r061, r062, r066, r067, r068, r069. Phần box bị xóa còn lại là vật quá nhỏ hoặc quá mờ, ví dụ box 17x9 trong r058, box 30x11 trong r064 và cụm bốn xe đỗ cuối đường trong r028 mà em không phân biệt được là ô tô hay khối tối. Em thêm một box `person` 14x31 cho người đi bộ bị bỏ sót trong r058, thêm hai box ô tô nhỏ trong r060 và sửa lại box người đi xe đạp thành không có nhãn ở r063. Trường hợp khó quyết định nhất là r029: bên phải có ba xe đỗ cách xa, box 40x13, 29x11 và 17x12 mờ nên em xóa, nhưng cùng hàng bên trái lại thiếu một xe con 15x10 nên em vẽ thêm; quyết định xóa và thêm trong cùng một ảnh cho thấy ngưỡng 12x12 pixel chỉ là hướng dẫn, thực tế còn phải nhìn độ rõ của vật.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 60.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.1 | 64.9 | 37.2 | 74.0 |
| synth_only | 35.4 | 41.1 | 29.6 | 95.5 |

Ở hàng `synth_only`, AP50 trên ảnh mô phỏng là 95.5 nhưng trên ảnh thật chỉ 35.4, hiệu số làm tròn một chữ số là 60.1 điểm. Trong `results/synth_only_misses.jpg`, ảnh r029 là một lần bỏ sót điển hình: chiếc bán tải màu trắng đỗ sát lề phải bị bỏ sót hoàn toàn và hiện bằng khung đỏ lớn, trong khi những xe đang chạy giữa đường vẫn được tìm thấy (khung xanh). Em nhận ra một khác biệt cốt lõi giữa hai nguồn ảnh: ảnh mô phỏng luôn có phương tiện ở tư thế đang chạy trên làn, nền dựng bằng, không nhiễu và không có phần ca pô của xe chụp, còn ảnh thật có xe đỗ ven đường, xe bị che một phần, bóng cây loang, mờ do chuyển động và dải sáng phản chiếu ở đáy khung hình. Ngoài ra ảnh mô phỏng chứa nhiều xe buýt mà quy tắc nhãn yêu cầu bỏ nên mô hình học phân bố lớp bị lệch, giải thích vì sao nó đạt 95.5 trên miền mô phỏng nhưng rơi xuống 35.4 trên ảnh thật.

## 3. Quá trình thử nghiệm

Lượt `thu1` đổi một yếu tố so với `real_only`: thêm 200 ảnh mô phỏng, không đặt bộ lọc `night`, `rain`, `fog`, không dùng `min_car`, `min_person` và không có `synth.exclude`, nên 200 ảnh được lấy từ đủ 448 ảnh theo thứ tự băm của seed 0; `datasets/thu1/train.txt` ghi 30 ảnh thật lặp một lần cộng 200 ảnh synthetic. Giả thuyết là mô hình sẽ gặp nhiều điều kiện ánh sáng và thời tiết hơn nên AP50 ảnh thật tăng. Kết quả đúng như mong đợi: 61.7 so với 51.1, tức cộng 10.6 điểm, trong đó AP50 person nhảy từ 37.2 lên 54.4 và AP50 synth đạt 99.8.

Lượt `thu2` chỉ giảm `synth.count` từ 200 xuống 100 để kiểm tra xem tác động đến từ lượng ảnh hay chỉ từ việc có ảnh synthetic. Kết quả 60.0, thấp hơn `thu1` 1.7 điểm nhưng vẫn cao hơn baseline 8.9 điểm, nên em kết luận hướng trộn hai nguồn là đúng và giữ 100 ảnh synthetic làm nền để cô lập tác động của augmentation ở các lượt sau.

Lượt `thu3` bật riêng `augment.fliplr` ở mức 0.5 trên nền `thu2`, giả thuyết là lật ngang sẽ tăng số xe chạy ngược chiều và giúp lớp car. Kết quả lại đi ngược: 57.6, giảm 2.4 điểm so với `thu2`; AP50 car nhích nhẹ từ 66.2 lên 68.3 nhưng AP50 person tụt từ 53.8 xuống 46.9. Mở `results/thu3_batch.jpg` em thấy box vẫn bám sát xe sau khi lật, nhưng người đi bộ bị lật sang tư thế hiếm gặp nên khó học, vì ảnh thật chỉ có người đi bộ theo một số hướng nhất định. Em không bỏ fliplr mà giữ nguyên và thêm một yếu tố nâng cao ở lượt kế để xem ghép ảnh có bù được phần đã mất hay không.

Lượt `thu4` thêm `augment.mosaic` ở mức 1.0 vào cấu hình `thu3`. Giả thuyết là ghép bốn ảnh sẽ cho mô hình thấy nhiều bối cảnh và nhiều tỷ lệ vật thể hơn trong cùng 400 bước. Đây là lượt tốt nhất: 69.7 AP50 ảnh thật, tăng 12.1 điểm so với `thu3` và 18.6 điểm so với `real_only`, AP50 person đạt 68.7 và AP50 car đạt 70.6. Trong `results/thu4_batch.jpg`, mỗi ô là bốn ảnh ghép, ảnh thật r046 và r059 nằm cạnh ảnh synthetic ban đêm hoặc trời mưa, phần còn trống được tô xám; vật thể nhỏ vẫn nhận ra được và box còn đúng vị trí, chứng tỏ phép ghép không làm lệch nhãn như em lo. Lượt này `offline` vẫn rỗng nên không tạo bản sao ngoại tuyến và không có tệp `thu4_augmented.jpg`; em cũng không sửa `scripts/augment.py`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.1 | 64.9 | 37.2 | 50.4 | 81.9 | 74.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.4 | 41.1 | 29.6 | 25.9 | 83.3 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 69.7 | 70.6 | 68.7 | 58.5 | 79.8 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 61.7 | 69.0 | 54.4 | 51.9 | 87.5 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 60.0 | 66.2 | 53.8 | 54.1 | 85.9 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 57.6 | 68.3 | 46.9 | 53.3 | 80.9 | 96.2 |

Cấu hình em chọn là `thu4`: real 1, synth.count 100, augment gồm fliplr 0.5 và mosaic 1.0, iterations 400, imgsz 480, freeze 10, seed 0. Nó đạt AP50 69.7 trên 24 ảnh thật, hơn `real_only` 18.6 điểm và hơn `synth_only` 34.3 điểm, đồng thời vẫn giữ AP50 synth ở mức 99.5 nên không phải đánh đổi miền mô phỏng. Tóm lại, trộn ảnh synthetic với ảnh thật là yếu tố quan trọng nhất (cộng 8.9 đến 10.6 điểm), ghép ảnh mosaic là yếu tố mạnh thứ hai (cộng 12.1 điểm khi thêm vào `thu3`), còn lật ngang một mình thì có hại (trừ 2.4 điểm) dù vẫn có lợi cho riêng lớp car. Giới hạn lớn nhất của bằng chứng là cả sáu lượt đều được so trên cùng 24 ảnh `test_real` mà em dùng để chọn cấu hình, nên con số 69.7 là điểm đã được chọn theo tập đánh giá và dễ lạc quan quá mức; chênh vài điểm AP50 cũng có thể đến từ cách lấy mẫu ảnh synthetic theo seed hoặc từ quá trình huấn luyện chứ không hoàn toàn do cấu hình. Vì vậy em chỉ coi kết luận là chắc khi `thu4` cải thiện so với `real_only` trên tập chấm riêng của Coach.
