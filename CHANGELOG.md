# Changelog

Nhật ký quá trình làm dự án, mục mới nhất ở trên. Mỗi mục ứng với một pull request hoặc một đợt commit.

Trừ khi ghi khác, accuracy là accuracy trên tập test, trung bình ± độ lệch chuẩn qua 10 cách chia train/test (seed 0–9), với $k$ và khoảng cách được chọn bằng cross-validation trên tập train. IoU là chất lượng mask phân đoạn so với trimap của bộ Oxford.

## Tiến triển kết quả

| Mốc | Accuracy | IoU phân đoạn | Ghi chú |
|---|---:|---:|---|
| Phiên bản đầu (18/11) | 58.0% | 0.655 | $k$ chọn trên chính tập test, một seed: con số lạc quan, không so sánh trực tiếp được |
| PR #1 (18/11) | 59.3% ± 3.6 | 0.655 | Cách đánh giá đúng đầu tiên |
| PR #2 (22/11) | 61.1% ± 2.8 | **0.716** | Đổi cách khởi tạo GrabCut |
| PR #3, #5 (23/11) | 61.1% ± 2.8 | 0.716 | Chỉ thêm công cụ đo và ghi lại thử nghiệm |
| PR #7 (23/11) | 65.4% ± 2.1 | 0.716 | Histogram HSV mịn hơn (16/16/16) |
| PR #8 (23/11) | 66.6% ± 2.9 | 0.716 | Vote theo khoảng cách; khảo sát cosine / χ² |
| PR #9 (23/11) | 67.1% ± 1.7 | 0.716 | H chỉ trên pixel có màu + tỷ lệ không màu |
| LBP mặc định (03/12) | **75.1% ± 2.3** | 0.716 | Màu + hình học + LBP; $k=15$ seed 42 |
| Oracle (tham khảo) | 72.5% ± 2.0 | 1.0 | Đặc trưng tính trên trimap, không LBP; không thuộc pipeline |

## [Chưa phát hành]

## 2026-12-03 — Mở ảnh trên luồng nền

PR [#27](https://github.com/imxyanua/pet-classifier-knn/pull/27).

**Sửa**
- Mở ảnh / ảnh mẫu chạy GrabCut trên luồng nền; cửa sổ không đơ khi chọn file.
- Tab Nhận dạng / Đánh giá dùng `pack` (fill/expand) trong CTkTabview để khung không bị co và che biểu đồ.

## 2026-12-03 — Bật LBP mặc định

PR [#26](https://github.com/imxyanua/pet-classifier-knn/pull/26).

**Thay đổi**
- `DEFAULT_FEATURE_GROUPS = color, geometry, texture` (70 chiều); GUI checkbox LBP mặc định bật; $k=15$.
- Accuracy chính thức **75.1% ± 2.3** (trước 67.1% ± 1.7). `seed=42`: 74.0%, 52/200 sai.
- Tắt LBP: `--features color,geometry` hoặc bỏ tick trên app.
- Tab Đánh giá: cuộn được, biểu đồ xếp dọc trong khung cố định (không bị che).

## 2026-12-03 — Ảnh phân đoạn sắc nét, bớt chèn layout

PR [#25](https://github.com/imxyanua/pet-classifier-knn/pull/25).

**Sửa**
- Ảnh gốc / mask trên GUI (và gallery) vẽ từ ảnh gốc phóng nét; mask phóng `INTER_NEAREST` + viền contour. Không còn phóng bản 192px đã Gaussian.
- Sidebar hẹp hơn, bỏ textbox trùng láng giềng, thẻ ảnh co theo khung để không che nội dung.

Không đổi pipeline / accuracy.

## 2026-12-03 — Làm lại giao diện app

PR [#24](https://github.com/imxyanua/pet-classifier-knn/pull/24).

**Thay đổi**
- Theme tối riêng (nền `#101218`), card góc bo, nút Nhận dạng nổi, sidebar cuộn được.
- Header có chip cache; tab Đánh giá có 3 thẻ số (accuracy, k, số chiều).
- Không đổi pipeline / accuracy.

## 2026-12-03 — App bật LBP thí nghiệm

PR [#23](https://github.com/imxyanua/pet-classifier-knn/pull/23).

**Thêm**
- Checkbox **LBP kết cấu (thí nghiệm)** trên tab Nhận dạng (mặc định tắt). Bật thì nhận dạng và đánh giá dùng thêm 10 bin LBP; tắt lại không cần trích cache.

Không đổi mặc định `evaluate.py` / accuracy 67.1% ± 1.7.

## 2026-12-03 — LBP kết cấu (thí nghiệm, không mặc định)

PR [#21](https://github.com/imxyanua/pet-classifier-knn/pull/21).

**Thêm**
- Nhóm `texture`: histogram LBP đều $P=8$, $R=1$ (10 bin) trên pixel mask. Cache version 5, vector 77 chiều.
- `--features color,geometry,texture`: **75.1% ± 2.3** (10 seed); chỉ LBP **64.3% ± 3.1**.

**Không đổi mặc định** (vẫn màu + hình học, 67.1% ± 1.7) dù LBP vượt ngưỡng ~3 điểm: đề bài bắt đặc trưng màu và hình dạng.

## 2026-12-03 — Ảnh mẫu và script mở app

PR [#20](https://github.com/imxyanua/pet-classifier-knn/pull/20).

**Thêm**
- `assets/examples/`: 5 ảnh (một giống một ảnh) copy từ Oxford trong `data/`, chọn ảnh test seed 42 đoán đúng và mask IoU cao.
- Tab Nhận dạng có mục **Ảnh mẫu**.
- `run-app.bat` / `run-eval.bat` để mở app hoặc chạy đánh giá từ Explorer.

Không đổi accuracy nhận dạng.

## 2026-12-03 — Điểm bỏ phiếu theo giống

PR [#19](https://github.com/imxyanua/pet-classifier-knn/pull/19).

**Thêm**
- `knn_vote_scores`: phiếu đều hoặc \(1/(d+\varepsilon)\), chuẩn hoá tổng 1, thứ tự `SELECTED_BREEDS`.
- Tab Nhận dạng hiện thanh điểm 5 giống. Nhãn thắng vẫn do `knn_predict_one` (phá hòa bằng khoảng cách trung bình).

Không đổi accuracy nhận dạng.

## 2026-12-03 — App mặc định CV và nhận dạng trên luồng nền

PR [#18](https://github.com/imxyanua/pet-classifier-knn/pull/18).

**Thay đổi**
- Mở app dùng \(k=19\), Manhattan, vote theo khoảng cách (CV `seed=42`); thanh \(k\) snap theo `K_CHOICES`.
- **Nhận dạng** chạy trên luồng nền; disable Mở ảnh / Nhận dạng khi đang xử lý.

Không đổi accuracy nhận dạng.

## 2026-12-02 — Gallery ảnh test đoán sai

PR [#17](https://github.com/imxyanua/pet-classifier-knn/pull/17).

**Thêm**
- `evaluate.py` ghi `docs/test_predictions.csv`: từng ảnh test của seed chi tiết (đường dẫn, nhãn thật/đoán, khoảng cách láng giềng gần nhất).
- `docs/error_gallery.png`: tối đa 16 ảnh sai, overlay mask GrabCut, ưu tiên các cặp nhầm lẫn đã phân tích (Mau→Pug, Sphynx→Samoyed/Mau, giống khác→Pug).
- Cấu hình gallery = `(metric, vote, k)` do CV chọn trên train; không chọn $k$ trên test.

Không đổi accuracy nhận dạng.

## 2026-11-23 — App láng giềng + xuất đánh giá

PR [#10](https://github.com/imxyanua/pet-classifier-knn/pull/10).

**Thêm**
- Tab nhận dạng hiện **ảnh** các láng giềng gần nhất (tối đa 8) kèm nhãn và khoảng cách — hữu ích khi thuyết trình.
- `evaluate.py --export-dir docs` (mặc định): ghi `docs/evaluation_summary.json`, vẽ lại `accuracy_k.png` và `confusion_matrix.png`.
- `knn_predict_one` trả thêm chỉ số láng giềng trong tập train.

Không đổi accuracy nhận dạng.

## 2026-11-23 — H trên pixel có màu

PR [#9](https://github.com/imxyanua/pet-classifier-knn/pull/9).

Pixel đen/xám/trắng có H gần như nhiễu. Pipeline mới:

- Chỉ tính $\mu_H$, $\sigma_H$ và histogram H trên pixel có $S \ge 40$ và $V \ge 40$.
- Thêm đặc trưng **tỷ lệ pixel không màu** (phân biệt Bombay/Samoyed/Mau với Pug/Sphynx).
- S, V và histogram S/V vẫn trên mọi pixel trong mask.
- `CACHE_VERSION` 3 → 4; màu 54 → 55 chiều (mặc định 59 → 60).

**Kết quả:** 66.6% ± 2.9 → **67.1% ± 1.7** (thấp nhất 65.0%, cao nhất 71.0%). Mức tăng trung bình nhỏ (trong ngưỡng dao động) nhưng độ lệch chuẩn giảm; CV vẫn chọn Manhattan + vote theo khoảng cách ở 10/10 seed. `seed=42`: test 68.0%.

**Chưa làm trong PR này:** histogram 2D H–S (cẩn thận số chiều).

## 2026-11-23 — Cải tiến k-NN (vote và khoảng cách)

PR [#8](https://github.com/imxyanua/pet-classifier-knn/pull/8).

**Thay đổi giữ lại**
- Vote theo khoảng cách: mỗi láng giềng góp $1/(d+\varepsilon)$ thay vì 1 phiếu; hòa vẫn phá bằng khoảng cách trung bình nhỏ hơn.
- Cross-validation chọn đồng thời `(metric, vote, k)`.
- Thêm cosine và χ² (hybrid: χ² trên histogram thô + L1 trên phần còn lại đã z-score) vào bảng khảo sát; app cho chọn metric/vote.

**Kết quả:** accuracy 65.4% ± 2.1 → **66.6% ± 2.9** (thấp nhất 62.0%, cao nhất 72.0%). CV chọn **Manhattan + vote theo khoảng cách** ở cả 10/10 seed. `seed=42`: CV 66.75% ($k=15$), test 66.0%. Với cùng $k$, vote theo khoảng cách cao hơn vote đều khoảng 1–2 điểm CV.

**Đã thử, CV không chọn**
- Cosine: gần Euclidean, dưới Manhattan.
- χ² trên histogram: kém rõ (CV đỉnh ~63%), dù đã giữ bin thô không z-score.

**Kết luận:** với đặc trưng hiện tại, cách gộp phiếu quan trọng hơn thêm metric mới. Manhattan + vote theo khoảng cách là cấu hình mặc định hợp lý; χ² không thay được L1 trên vector hỗn hợp thống kê + histogram + hình học.

## 2026-11-23 — Histogram HSV mịn hơn

PR [#7](https://github.com/imxyanua/pet-classifier-knn/pull/7).

Sau khi phân đoạn gần như bão hòa (khoảng cách tới oracle ~11 điểm), hướng tiếp theo là làm giàu đặc trưng màu — nhóm mang phần lớn thông tin nhận dạng.

**Thay đổi giữ lại**
- Histogram HSV từ 8/4/4 bin → **16/16/16** bin (màu 22 → 54 chiều; mặc định màu + hình học 27 → 59 chiều).
- `CACHE_VERSION` 2 → 3 để buộc trích lại cache.
- Test đặc trưng không còn gắn cứng số 34; dùng `COLOR_DIMS` / `GEOMETRY_DIMS` / `HU_DIMS`.

**Kết quả:** accuracy 61.1% ± 2.8 → **65.4% ± 2.1** (thấp nhất 63.5%, cao nhất 70.0%); accuracy cross-validation tăng ở cả 10/10 seed. `seed=42` chọn Manhattan $k=15$, test 63.5%. Chỉ màu đạt 63.7% ± 2.5; thêm Hu đạt 66.6% ± 2.4 (chênh trong ngưỡng dao động, mặc định vẫn bỏ Hu).

**Đã thử, không giữ** (không vượt rõ baseline 61.1% hoặc kém hơn 16/16/16)
- H dạng vòng tròn ($\cos$/$\sin$) thay $\mu_H$.
- Thống kê Lab thêm vào vector màu.
- Các biến thể bin khác (ví dụ chỉ tăng H).

**Kết luận:** với mask hiện tại, tăng độ phân giải histogram HSV là cách tăng accuracy rõ nhất trong các chỉnh sửa đặc trưng màu đã thử. Phân đoạn vẫn là trần cứng (oracle 72.5%); bước tiếp theo hợp lý là cải tiến khoảng cách/vote của k-NN hoặc (ngoài đề) đặc trưng kết cấu cho Egyptian Mau.

## 2026-11-23 — Thử nghiệm cải thiện phân đoạn

PR [#3](https://github.com/imxyanua/pet-classifier-knn/pull/3), [#5](https://github.com/imxyanua/pet-classifier-knn/pull/5) (thay cho [#4](https://github.com/imxyanua/pet-classifier-knn/pull/4), bị GitHub tự đóng khi nhánh nền bị xóa).

Mục tiêu: nhiều ảnh chỉ phân đoạn được mặt con vật, hoặc lẫn nền vào con vật.

**Thêm**
- `evaluate_segmentation.py` xếp ảnh phân đoạn sai nặng thành *thiếu thân* (recall < 0.6), *dính nền* (precision < 0.6) hoặc *cả hai*.
- Tùy chọn `--split train|test` để chỉ tinh chỉnh trên tập train.
- Thí nghiệm oracle: phân đoạn hoàn hảo cho accuracy 72.5%, cao hơn hiện tại khoảng 11 điểm.

**Đã thử, không giữ** (không biến thể nào tăng accuracy vượt mức dao động)
- 256/320px, GrabCut hai lượt: thiếu thân 75 → 39 ảnh nhưng dính nền 67 → 83, accuracy cross-validation giảm ở 10/10 seed.
- Khởi tạo bằng saliency: dính nền 67 → 31 ảnh nhưng thiếu thân tăng gấp 2–2.5 lần.
- Giữ nhiều vùng, kênh kết cấu, giữ vùng chứa tâm, phép mở lớn hơn, tính màu trên lõi mask, tự chọn mask theo khác biệt màu.

**Kết luận:** lấy thêm thân thường kéo theo dính nền, và ngược lại. Phân đoạn vẫn là nguồn lỗi lớn nhất nhưng cần một phương pháp khác hẳn để thu hẹp khoảng cách tới oracle.

## 2026-11-22 — Cải thiện phân đoạn GrabCut

PR [#2](https://github.com/imxyanua/pet-classifier-knn/pull/2).

**Thay đổi**
- GrabCut khởi tạo bằng mask thay vì hình chữ nhật cách mép 8%: 1% sát mép là nền chắc chắn, dải 5% là "có thể là nền", elip 20% ở tâm là "chắc chắn là con vật"; 5 vòng thay vì 1; cố định seed để kết quả lặp lại được.
- Trích đặc trưng chạy song song trên nhiều nhân CPU (1.000 ảnh khoảng 45 giây).
- Biểu đồ trong app: số trên thanh màu, vạch chia, viền khung chuyển sang màu trắng để đọc được trên nền tối.

**Thêm**
- `download_data.py --trimaps` và `evaluate_segmentation.py`: chấm IoU, precision, recall của mask so với trimap. Trimap chỉ dùng để chấm điểm, không dùng để trích đặc trưng.

**Kết quả:** IoU 0.655 → 0.716, ảnh sai nặng 27.4% → 22.1%, accuracy 59.3% → 61.1%, accuracy cross-validation tăng ở 10/10 seed.

**Đã thử, không giữ:** chạy lại GrabCut khi mask quá lớn, tự cắt khung viền ảnh, GrabCut trên không gian màu Lab.

## 2026-11-18 — Đánh giá bằng cross-validation

PR [#1](https://github.com/imxyanua/pet-classifier-knn/pull/1).

**Sửa**
- Trước đây $k$ được chọn trên chính tập test rồi báo cáo trên tập test đó (rò rỉ dữ liệu). Giờ $k$ và khoảng cách được chọn bằng cross-validation 5 fold chỉ trên tập train, tập test chỉ dùng một lần, lặp 10 seed.

**Thêm**
- `knn/validation.py`: k-fold phân tầng, cross-validation, chọn tham số.
- Precision, recall, F1 theo từng lớp.
- `evaluate.py --seed --folds --repeats --features`.
- 15 unit test cho phần k-NN tự cài.

**Thay đổi**
- Dải $k$ mở rộng từ 1–11 lên 1–25, vì cross-validation hay chọn đúng giá trị lớn nhất của dải cũ.
- Bỏ Hu moments khỏi bộ đặc trưng mặc định (một mình chỉ gần mức đoán bừa); vẫn được cache để so sánh.

**Kết quả:** 59.3% ± 3.6. Sửa luôn một kết luận sai của phiên bản đầu: 5 đặc trưng hình học *có* giúp khi $k$ được chọn đúng cách.

## 2026-11-18 — Tài liệu

- Thư mục `docs/` gồm 6 phần: tổng quan, phân đoạn, đặc trưng, k-NN, đánh giá, hướng cải thiện.
- README viết lại theo pipeline và kết quả; công thức đổi sang cú pháp `$...$` để hiển thị được trên GitHub.

## 2026-11-18 — Pipeline đầu tiên

- Tiền xử lý (resize 192px, Gaussian blur) và phân đoạn bằng GrabCut.
- Đặc trưng màu HSV (thống kê + histogram) và hình dạng (5 đặc trưng hình học + 7 Hu moments); lúc đó 34 chiều với histogram 8/4/4.
- k-NN tự cài bằng NumPy (Euclidean, Manhattan), chuẩn hóa z-score, chia tập phân tầng, accuracy, ma trận nhầm lẫn. Không dùng scikit-learn.
- Cache đặc trưng vào `features_cache.npz`.
- `evaluate.py` khảo sát $k$ và khoảng cách.
- Desktop app CustomTkinter: nhận dạng từng ảnh, xem k láng giềng, biểu đồ đánh giá.
- Code chia thành các package `features/`, `knn/`, `dataset/`, `gui/`.

**Kết quả:** 58.0% (Manhattan, $k=5$), con số lạc quan vì $k$ được chọn trên tập test.

## 2026-11-17 — Dữ liệu

- Bộ Oxford-IIIT Pet: `raw_data/images.tar.gz` (lưu bằng Git LFS), ảnh giải nén, file torrent dự phòng.
- `download_data.py` tải và lọc 5 giống: Pug, Samoyed, Bombay, Egyptian Mau, Sphynx.
- `data/`: 200 ảnh mỗi giống, tổng 1.000 ảnh.
