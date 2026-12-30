# cass-lab

Kiểm chứng số học chính xác (Fraction) các con số trong abstract
"CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in
Looped Language Models" (arXiv:2612.46493, Xinpei Gao, nộp 29/12/2026).
Chỉ đọc abstract chính thức nên không chạy mô hình looped hay GPU nào;
lab kiểm tra các con số in ra tự hàm ý điều gì và phần nào không có số
đi kèm.

## Abstract nói gì

Mô hình ngôn ngữ looped tái dùng khối Transformer chung để tăng độ sâu
hiệu dụng, nhưng recurrence tuần tự từng token bóp nghẹt decoding tự
hồi quy. Self-speculative decoding pipeline token ứng viên qua các vị
trí và độ sâu, nhưng mở rộng batch bừa bãi lãng phí compute vào nhánh
bị loại và thổi phồng độ trễ mỗi bước. CASS (Critical-Path-Aware
Scheduling) ghép quản lý vòng đời ứng viên theo phản hồi với phân bổ
speculative nhạy chi phí: giữa các call, giữ hidden/KV state đã cache
bằng reversible subtree pausing và hoãn suffix retrieval tới main chain
thực thi được tiếp theo; trong mỗi call, bó ứng viên với tổ tiên tiền
đề nhân quả và tối đa hóa surrogate critical-path một bước so với độ
trễ GPU biên. Dưới causal closure, lợi ích surrogate rút gọn chính xác
thành khối lượng xác suất terminal cộng theo nút, cho phép chọn batch
chung nhanh được định giá bằng chi phí CUDA Graph Pre/Core/Coda đã
profile. Trên 5 checkpoint từ 2 họ mô hình looped, CASS đạt speedup
2,64–6,48x so với AR full-depth trên RTX 4090, hơn phương pháp cạnh
tranh nhanh nhất 4,8–18,1% trên cả 10 panel đánh giá. Trong so sánh có
kiểm soát với thực thi maximum-width, CASS cắt recurrent computation
37,9–40,9% đồng thời cải thiện throughput trên cả 4 thiết lập
model–GPU. Trên RTX A6000, CASS đạt speedup 7,15x so với AR trên Main
Suite.

Abstract không in: tên/cỡ 5 checkpoint hay số vòng lặp, tên phương pháp
cạnh tranh, throughput/latency tuyệt đối ở bất kỳ thiết lập nào, tỉ lệ
chấp nhận ứng viên, kích thước batch/width, độ dài prompt, chất lượng
đầu ra so với AR (tương đương chính xác hay xấp xỉ), hay độ phân tán
giữa các lần chạy.

## Phát hiện

- **Khoảng speedup rộng gấp 27/11 ≈ 2,45x.** 2,64x còn 25/66 ≈ 37,88%
  thời gian AR (cắt 62,12%), 6,48x còn 25/162 ≈ 15,43% (cắt 84,57%).
  Abstract không nói đầu nào thuộc checkpoint nào, nên "2,64–6,48x" là
  khoảng trên 5 checkpoint/2 họ chứ không phải một con số của một mô
  hình — mô hình loop càng sâu càng dễ thắng AR full-depth, và độ sâu
  vòng lặp không được in.
- **Ba con số chính, ba baseline khác nhau.** Speedup so với AR
  full-depth, biên 4,8–18,1% so với cạnh tranh nhanh nhất, cắt
  recurrent 37,9–40,9% so với maximum-width. Ghép chúng thành một câu
  chuyện duy nhất là sai mẫu số: không suy được CASS cắt bao nhiêu
  compute so với AR, hay cạnh tranh nhanh nhất cắt bao nhiêu so với
  maximum-width.
- **Biên phần trăm không phải thời gian tiết kiệm.** Hơn cạnh tranh
  +4,8% throughput chỉ là 600/131 ≈ 4,58% wall time, +18,1% là
  18100/1181 ≈ 15,33%. Khoảng biên rộng 181/48 ≈ 3,77x theo tỉ lệ
  phần trăm. Ghép chéo hai khoảng, speedup của chính đối thủ nhanh
  nhất so với AR chỉ bị chặn trong ~2,235–6,183x — không ghép cặp được
  panel nào với panel nào.
- **Thắng 10/10 panel, nhưng panel không độc lập.** 10 panel trên 5
  checkpoint là trung bình 2 panel mỗi checkpoint; sign-test đồ chơi
  p = 1/1024 ≈ 0,098% chỉ đúng nếu 10 panel độc lập, trong khi các
  panel cùng checkpoint chia sẻ mô hình, phần cứng và profile chi phí.
  Tương tự "cải thiện throughput trên cả 4 thiết lập model–GPU" là
  p đồ chơi 1/16, và 4 thiết lập ít hơn lưới đầy đủ 5 checkpoint × 2
  GPU = 10 — so sánh có kiểm soát chạy trên tập con không được nêu tên.
- **Cắt compute 37,9–40,9% không kèm mức tăng throughput.** Còn
  59,1–62,1% recurrent computation; trần đồ chơi nếu recurrent là
  toàn bộ chi phí là 1000/621 ≈ 1,610x tới 1000/591 ≈ 1,692x so với
  maximum-width, nhưng mức cải thiện throughput thật trên 4 thiết lập
  không được in một con số nào. Khoảng cắt hẹp (rộng đúng 3,0 điểm,
  tỉ lệ 409/379 ≈ 1,079x) so với khoảng speedup rộng 2,45x — phần biến
  thiên nằm ở baseline/checkpoint chứ không ở tỉ lệ cắt.
- **7,15x trên A6000 cao hơn cả đầu trên 4090.** 715/648 ≈ 1,103x đầu
  6,48x của RTX 4090, còn 20/143 ≈ 13,99% thời gian AR. Nhưng speedup
  là tỉ lệ so với AR trên cùng GPU: GPU yếu hơn làm baseline AR chậm
  hơn và thổi phồng tỉ lệ, nên 7,15x không có nghĩa throughput tuyệt
  đối trên A6000 cao hơn 4090 — abstract không in tokens/giây ở đâu cả
  để phân xử.
- **Không số chất lượng, không tỉ lệ chấp nhận.** Self-speculative
  decoding có thể giữ nguyên phân phối đầu ra nếu xác minh chính xác,
  nhưng abstract không tuyên bố tương đương đầu ra cũng không in điểm
  chất lượng; tỉ lệ chấp nhận ứng viên — biến quyết định mọi speedup
  speculative — cũng vắng mặt, nên không tách được đóng góp của lịch
  trình khỏi độ dễ đoán của checkpoint.
- **Đồ chơi causal closure lật thứ hạng.** Ứng viên B khối lượng
  terminal 0,45 trông hiệu quả nhất nếu bỏ qua tổ tiên (0,450/đơn vị
  độ trễ), nhưng bó nhân quả B+B1+B2 chỉ đạt 49/300 ≈ 0,163, thua A
  (0,300) và C (9/40 = 0,225). Đây đúng là cái bẫy surrogate cộng theo
  nút của CASS phải định giá: tổ tiên đã lên lịch rồi thì miễn phí
  (B trở lại 0,450), nên giá trị một ứng viên phụ thuộc trạng thái
  batch hiện tại chứ không cố định.

## Chạy

```bash
python3 -m unittest -v   # 16 test
python3 benchmark.py     # 6 bảng kiểm chứng
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact-arithmetic (Fraction) audit of the CASS abstract
(arXiv:2612.46493). Findings: the 2.64-6.48x speedup range is 27/11
~2.45x wide across 5 checkpoints with no per-checkpoint pairing; the
three headline numbers use three different baselines (full-depth AR,
fastest competitor, maximum-width) and cannot be chained; +4.8%/+18.1%
throughput margins are only ~4.58%/~15.33% wall-time savings, and the
competitor's own speedup is only bounded to ~2.235-6.183x; 10/10 panels
over 5 checkpoints are not independent (toy sign-test 1/1024), and the
4 model-GPU settings are a subset of the 5x2 grid; the 37.9-40.9%
recurrent-compute cut comes with no throughput number (toy
compute-bound ceiling 1.610-1.692x); 7.15x on an A6000 exceeds the 4090
maximum (715/648) but a weaker GPU inflates the ratio against its own
AR baseline; no output-quality or acceptance-rate numbers are printed;
a toy causal-closure bundle flips the naive candidate ranking
(0.450 -> 49/300).
