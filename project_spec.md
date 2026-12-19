# ĐỀ CƯƠNG & MÔ TẢ DỰ ÁN
## Khai phá dữ liệu, phân loại hình thái và phát hiện sớm biến động sốc (Price Shock) trên chuỗi thời gian XAUUSD

- **Môn học:** Phân tích và Khai phá dữ liệu (Data Analysis & Data Mining)
- **Repo GitHub:** https://github.com/dohoangminh-vn/xauusd-shock-mining
- **Bài toán cốt lõi:** Khai phá dữ liệu chuỗi thời gian tài chính chuyên sâu (EDA & Kiểm định thống kê), khám phá cấu trúc bất thường không giám sát (Shock Morphology Clustering & Anomaly Detection), và xây dựng lộ trình mô hình hóa tăng tiến cho bài toán **cảnh báo sớm sự kiện sốc giá** trên dữ liệu mất cân bằng có tính đến yếu tố chuỗi thời gian và dịch chuyển phân phối (Concept Drift).
- **Quy mô nhóm:** 4 thành viên | **Thời lượng:** 10 ngày

---

## 1. Bối cảnh, Vấn đề & Thách thức Khai phá dữ liệu

### Bối cảnh miền ứng dụng
Thị trường vàng giao ngay (**XAUUSD**) có thanh khoản lớn nhưng thường xuyên xuất hiện các cú **biến động sốc (Price Shock)** — những nhịp trượt giá cực đoan trong thời gian ngắn do tin tức kinh tế vĩ mô, biến động địa chính trị hoặc hiệu ứng thanh lý dây chuyền. Trong thực tế quản trị rủi ro tài chính và giám sát thị trường, việc **nhận diện đặc trưng, phân loại hình thái và cảnh báo sớm** các cú shock là nền tảng quan trọng để phòng ngừa tổn thất đuôi (tail risk).

### Vì sao bài toán này không tầm thường dưới góc độ Khai phá dữ liệu?
Thay vì chỉ đặt ngưỡng tĩnh trên một chỉ báo đơn lẻ, bài toán phát hiện sớm shock trên chuỗi thời gian XAUUSD hội tụ 4 thách thức kinh điển của Khai phá dữ liệu:
1. **Phân phối đuôi dày (Fat-tailed) & Mất cân bằng lớp nghiêm trọng:** Phần lớn thời gian thị trường dao động bình thường; các sự kiện shock kéo dài chỉ chiếm tỷ lệ rất nhỏ (khoảng 2–5%) nhưng mang rủi ro lớn nhất.
2. **Đánh đổi chi phí bất đối xứng & Nhiễu giật giả (False Spike):**
   - **Bỏ sót shock thật (False Negative):** Không kịp cảnh báo trước các nhịp trượt giá cực đoan.
   - **Báo động giả (False Positive):** Nhầm các nhịp rung lắc / giật râu tức thời rồi hồi ngay thành shock kéo dài, gây nhiễu hệ thống cảnh báo.
3. **Tính phụ thuộc thời gian & Đánh giá cấp sự kiện:** Các cây nến liên tiếp có tự tương quan mạnh; một cơn shock thường kéo dài nhiều nến, nên việc đánh giá chỉ bằng metric từng dòng (candle-level) là chưa đủ — cần mở rộng sang đánh giá cấp sự kiện (event-level).
4. **Tính không dừng & Dịch chuyển phân phối (Non-stationarity & Concept Drift):** Mặt bằng giá vàng và chế độ biến động thay đổi rõ rệt qua từng năm và từng phiên giao dịch (Á / Âu / Mỹ), đòi hỏi đặc trưng bất biến thang giá và kiểm chứng theo trục thời gian cuốn chiếu.

### Định hướng giải quyết
Dự án không dừng ở việc phân lớp nhị phân đơn thuần, mà xây dựng một **hệ thống khai phá đa tầng có lộ trình cải tiến rõ ràng**:
- **Tầng khám phá tri thức:** Phân tích thống kê đuôi dày theo phiên và phân cụm các **hình thái shock** điển hình (nhịp giật râu hồi nhanh vs. shock trượt một chiều kéo dài vs. giằng co biên độ lớn).
- **Tầng phát hiện sớm:** Dự báo nguy cơ bùng phát / tiếp diễn **shock kéo dài trong cửa sổ tương lai gần $[t+1, t+H]$** từ các đặc trưng nhân quả đa cửa sổ, tiến triển có đối chứng từ quy tắc thống kê -> học không giám sát -> mô hình dễ giải thích -> mô hình phi tuyến xử lý mất cân bằng + hiệu chỉnh xác suất + hậu xử lý cấp sự kiện.

---

## 2. Câu hỏi nghiên cứu (Research Questions)

1. **RQ1 — Khai phá quy luật & Cấu trúc hình thái Shock (EDA & Unsupervised Pattern Discovery):**
   Trên dữ liệu XAUUSD M15, các sự kiện shock phân bố như thế nào theo phiên giao dịch (Á, Âu, Mỹ, giao thoa Âu–Mỹ) và thứ trong tuần? Khi phân cụm không giám sát, các cú shock có tách thành các **hình thái đặc trưng rõ rệt** không, và những đặc trưng nhân quả nào có sự khác biệt có ý nghĩa thống kê lớn nhất giữa giai đoạn bình thường và giai đoạn chuẩn bị/chớm shock?
2. **RQ2 — Lộ trình cải tiến mô hình trên dữ liệu mất cân bằng (Model Progression & Imbalanced Learning):**
   Khi tiến triển lần lượt qua các cấp độ — *Baseline luật ngưỡng* -> *Phát hiện bất thường không giám sát (`Isolation Forest`, `LOF`)* -> *Mô hình dễ giải thích (`Decision Tree`, `Logistic Regression`)* -> *Mô hình phi tuyến (`Random Forest`, `LightGBM`) kết hợp đặc trưng đa cửa sổ, xử lý mất cân bằng, hiệu chỉnh xác suất và lọc hậu xử lý cấp sự kiện* — từng bước cải tiến mang lại mức tăng thực chất bao nhiêu trên cả chỉ số cấp nến (`PR-AUC`, `F2`) lẫn cấp sự kiện (`Event Recall`, `False Alarms/Week`, `Lead Time`)?
3. **RQ3 — Độ bền theo thời gian, Khả năng giải thích & Phân tích lỗi (Temporal Robustness & Explainability):**
   Hiệu năng mô hình biến động ra sao dưới cơ chế kiểm chứng cuốn chiếu theo thời gian (`Expanding-Window CV`) trước hiện tượng dịch chuyển phân phối (Concept Drift)? Những nhóm đặc trưng nào thực sự mang lại tín hiệu dự báo (qua `Ablation Study`, bộ luật `Decision Tree` và `SHAP`), và mô hình hoạt động ra sao trên từng phiên giao dịch cũng như từng cụm hình thái shock?

---

## 3. Dữ liệu, Định nghĩa nhãn chuẩn & Nguyên tắc chống rò rỉ

### Nguồn dữ liệu đã chốt
- **Dataset (Kaggle):** `novandraanugrah/xauusd-gold-price-historical-data-2004present`
  - Đường dẫn: https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present
- **Khung thời gian sử dụng:** **M15** (15 phút), định dạng `OHLCV` (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`).
- **Lát cắt thời gian:** Lọc lấy **4–5 năm gần nhất** có trong file (chốt chính xác mốc ngày sau khi kiểm tra file gốc ở Ngày 1) để đảm bảo cấu trúc thị trường cập nhật nhưng vẫn đủ nhiều chế độ biến động để kiểm chứng theo thời gian.

### 4 lưu ý đặc thù của bộ dữ liệu (bắt buộc xử lý & trình bày trong báo cáo)
1. **Định dạng phân cách CSV:** File thường dùng dấu chấm phẩy `;` (`pd.read_csv(..., sep=";")`; kiểm tra trực tiếp 5 dòng đầu khi tải về).
2. **Bất biến thang giá (Scale-Invariance):** Giá vàng tăng mạnh qua các năm; **tuyệt đối không dùng chênh lệch giá tuyệt đối (USD)** để định nghĩa nhãn hay tạo đặc trưng. Mọi phép đo phải ở dạng tương đối (`%`, `log-return`, hoặc chuẩn hóa theo `ATR` / độ lệch chuẩn trượt).
3. **Bản chất cột `Volume`:** Vì XAUUSD là thị trường OTC/Forex, cột `Volume` là **tick volume** (số lần cập nhật báo giá trong 15 phút, phản ánh cường độ hoạt động thị trường), không phải tổng khối lượng vàng giao dịch tập trung.
4. **Múi giờ & Ranh giới nghỉ cuối tuần:** Xác định chính xác múi giờ của cột `Date` trước khi gắn nhãn phiên giao dịch (Á / Âu / Mỹ), đồng thời đánh dấu ranh giới nghỉ cuối tuần (Thứ 6 – Thứ 2) để không tính nhầm gap mở cửa đầu tuần thành biến động nội phiên.

### Định nghĩa nhãn Shock chống lỗi "tự chứng minh" (Anti-Tautology Forward-Window Labeling)
> **Tránh bẫy phổ biến:** Không định nghĩa `Shock(t) = 1` bằng chính công thức ngưỡng của nến $t$ (ví dụ `Range(t) > 3 * ATR(t)`) rồi dùng đặc trưng tại $t$ để phân lớp — vì mô hình chỉ học lại đúng công thức ngưỡng do người làm đặt ra.

Nhãn mục tiêu $y_t \in \{0, 1\}$ tại thời điểm đóng nến $t$ được định nghĩa hoàn toàn dựa trên **diễn biến tương lai trong cửa sổ $[t+1, t+H]$** (mặc định $H = 4$ nến M15 = 60 phút; kiểm tra độ nhạy với $H \in \{2, 4, 8\}$ trên `Train/Val`):
1. **Cường độ biến động cực đoan (Scale-Invariant Magnitude):** Đo biên độ dịch chuyển cực đại trong cửa sổ tương lai $[t+1, t+H]$ chuẩn hóa theo độ biến động nền nhân quả tại thời điểm $t$ (ví dụ $\text{ATR}_{N}(t)$ hoặc độ lệch chuẩn trượt của `log-return` tính trên dữ liệu $\le t$):
   $$M_{t, H} = \frac{\max_{1 \le k \le H} |C_{t+k} - C_t|}{\text{ATR}_{N}(t)}$$
   *(hoặc dùng biên độ cực trị High–Low trong $[t+1, t+H]$ chia $\text{ATR}_{N}(t)$ — nhóm chốt 1 công thức thống nhất trong Ngày 2 và ghi rõ trong `docs/research_log.md`).*
2. **Tính kéo dài / định hướng (Directional Persistence — lọc nhiễu giật râu):** Tính tỷ số hiệu quả định hướng trong cửa sổ tương lai:
   $$E_{t, H} = \frac{|C_{t+H} - C_t|}{\sum_{k=1}^{H} |C_{t+k} - C_{t+k-1}|} \in [0, 1]$$
   Một nến $t$ được gắn nhãn `Sustained Shock (1)` khi đồng thời thỏa mãn $M_{t, H} \ge \tau_M$ **và** $E_{t, H} \ge \tau_E$, trong đó ngưỡng phân vị cực trị $\tau_M$ (ví dụ phân vị $P_{95}$ hoặc $P_{97}$) và $\tau_E$ **chỉ được ước lượng trên tập `Train`** rồi áp cố định cho `Validation` và `Test`.
3. **Loại trừ ranh giới cuối tuần:** Các nến mà cửa sổ $[t+1, t+H]$ cắt qua khoảng nghỉ cuối tuần/ngày lễ sẽ được đánh dấu loại khỏi tập huấn luyện–đánh giá để tránh gán nhãn nhầm gap mở cửa.

### Nguyên tắc chống rò rỉ dữ liệu & Đảm bảo tái lập (Zero Data Leakage & Reproducibility)
- **Chia dữ liệu tuần tự theo trục thời gian (Temporal Split):** Tuyệt đối **không** dùng `train_test_split` ngẫu nhiên hay random k-fold. Chia tuần tự theo mốc thời gian: `Train` (~60%, ví dụ 3 năm đầu) -> `Validation` (~20%, năm kế tiếp, dùng chọn đặc trưng, siêu tham số và ngưỡng) -> `Test` (~20%, năm mới nhất, giữ kín hoàn toàn cho lần đánh giá cuối cùng).
- **Kiểm chứng cuốn chiếu theo thời gian (Expanding-Window Temporal CV):** Trên phần `Train + Validation`, bổ sung 3–4 cửa sổ mở rộng tuần tự (ví dụ mỗi bước 6 tháng/1 năm) để báo cáo `Mean ± Std` và đo mức độ suy giảm do Concept Drift.
- **Đặc trưng nhân quả 100% (Causal Features):** Mọi đặc trưng tại nến $t$ chỉ sử dụng dữ liệu từ thời điểm đóng nến $t$ trở về quá khứ ($\le t$).
- **Cô lập toàn bộ bước `fit`:** Mọi bước chuẩn hóa (scaling), ước lượng ngưỡng nhãn $(\tau_M, \tau_E)$, chọn lọc đặc trưng, huấn luyện `K-Means` / `Isolation Forest`, tính `class_weight` hoặc resampling (`SMOTE` / undersampling), hiệu chỉnh xác suất và chọn ngưỡng quyết định chỉ được `fit` trên `Train` (hoặc từng fold huấn luyện của Expanding-Window CV).
- **Tái lập hoàn toàn:** Cố định `random_seed` thống nhất cho `random`, `numpy`, `scikit-learn` và `LightGBM`; toàn bộ bảng số liệu và biểu đồ trong báo cáo được sinh tự động từ file kết quả `.csv` / `.json`.

---

## 4. Quy trình Khai phá & Phân tích dữ liệu (CRISP-DM)

```text
[1] Tiền xử lý dữ liệu XAUUSD M15 (OHLCV, lọc 4–5 năm, đánh dấu phiên & cuối tuần)
       │
       ▼
[2] EDA chuyên sâu & Kiểm định thống kê (Đuôi dày, ACF, Theo phiên, Mann-Whitney U + Effect Size)
       │
       ▼
[3] Định nghĩa nhãn Forward-Window Shock & Khám phá không giám sát
    (Phân cụm hình thái Shock: K-Means / Hierarchical + Anomaly Detection: Isolation Forest / LOF)
       │
       ▼
[4] Kỹ thuật đặc trưng nhân quả đa cửa sổ (4 nhóm) & Chọn lọc đặc trưng (Corr, Mutual Info)
       │
       ▼
[5] Lộ trình mô hình hóa tăng tiến (5 cấp độ: Rule -> Unsupervised -> Interpretable ->
    Nonlinear + Imbalance Benchmark + Calibration/Threshold F2 -> Event Post-Processing)
       │
       ▼
[6] Đánh giá 2 cấp độ (Candle + Event) + Expanding-Window CV + SHAP + Ablation + Error Analysis
```

### Nội dung chi tiết từng bước

#### Bước 1: Tiền xử lý & Làm sạch dữ liệu
- Kiểm tra và loại bỏ timestamp trùng lặp; kiểm tra tính hợp lệ OHLC (`High >= max(Open, Close)`, `Low <= min(Open, Close)`, giá > 0, `Volume >= 0`).
- Phân biệt rõ khoảng nghỉ cuối tuần/ngày lễ với lỗi thiếu nến trong phiên; xử lý thiếu nến theo nguyên tắc không nội suy bằng dữ liệu tương lai.
- Chuẩn hóa múi giờ và gắn nhãn 4 khung phiên giao dịch: *Phiên Á*, *Phiên Âu*, *Giao thoa Âu–Mỹ*, *Phiên Mỹ*.

#### Bước 2: Phân tích khai phá dữ liệu & Kiểm định thống kê (Trọng tâm môn học)
- **Phân tích phân phối & đuôi dày:** Tính Skewness, Excess Kurtosis, vẽ biểu đồ mật độ và QQ-plot so với phân phối chuẩn cho `log-return` và biên độ chuẩn hóa.
- **Tính tụ cụm biến động (Volatility Clustering):** Kiểm tra tự tương quan (ACF) của `|log-return|` và biên độ chuẩn hóa để chứng minh tồn tại tín hiệu quá khứ trước/trong các giai đoạn biến động mạnh.
- **Phân tích theo thời gian & chế độ thị trường:** Bản đồ nhiệt (heatmap) tần suất shock theo *giờ trong ngày × thứ trong tuần* và biến động tỷ lệ shock qua từng năm (nhận diện Concept Drift).
- **Kiểm định thống kê có định lượng độ lớn ảnh hưởng:** Dùng **Mann–Whitney U test** (phi tham số, phù hợp phân phối đuôi dày) kèm **Effect Size** (Cliff's Delta hoặc Rank-Biserial correlation) và hiệu chỉnh đa kiểm định (**Benjamini–Hochberg FDR** hoặc **Bonferroni**) để xếp hạng các đặc trưng phân tách tốt nhất giữa lớp `Shock` và `Bình thường` trên `Train`.

#### Bước 3: Khám phá cấu trúc không giám sát (Unsupervised Data Mining)
- **Phân cụm hình thái Shock (Shock Morphology Clustering):**
  - Trích xuất bộ vector mô tả hình thái hậu kiểm của các sự kiện biến động mạnh trên tập `Train` (biên độ tích lũy chuẩn hóa, hiệu quả định hướng, tỷ lệ rút râu trên/dưới, thời lượng cơn shock, mức độ hồi giá sau $H$ nến).
  - Áp dụng **K-Means** (đối chứng với **Hierarchical Clustering** hoặc **GMM**), chọn số cụm $K$ khách quan bằng `Silhouette Score` và `Davies–Bouldin Index` (cùng Elbow).
  - Mục tiêu: Rút trích các kiểu shock đặc trưng có thể giải thích được (ví dụ: *Cụm 1: Giật râu hồi nhanh / Flash Spike*, *Cụm 2: Shock trượt một chiều kéo dài / Sustained Trend Shock*, *Cụm 3: Giằng co biên độ lớn hai chiều / Two-Sided Chop*) và đối chiếu tỷ lệ xuất hiện theo phiên.
- **Phát hiện bất thường không giám sát (Unsupervised Anomaly Detection):**
  - Huấn luyện `Isolation Forest` và `Local Outlier Factor (LOF)` trên không gian đặc trưng nhân quả của tập `Train` (không dùng nhãn $y$) để đánh giá xem thuật toán phát hiện bất thường thuần túy nhận diện được bao nhiêu % các cú shock tương lai.

#### Bước 4: Kỹ thuật đặc trưng nhân quả đa cửa sổ & Chọn lọc đặc trưng
Xây dựng **16–20 đặc trưng nhân quả** (tuyệt đối bất biến thang giá), chia thành **4 nhóm rõ ràng** để phục vụ trực tiếp cho `Ablation Study`:
1. **Nhóm 1 — Biến động đa cửa sổ & Nén/Nở biến động (Multi-Scale Volatility):** `Range / ATR`, tỷ số `ATR_ngắn / ATR_dài` (ví dụ `ATR(4)/ATR(32)` đo chuyển pha nén -> bùng nổ), độ lệch chuẩn trượt `log-return` đa cửa sổ, độ rộng Bollinger Band chuẩn hóa (volatility squeeze), ước lượng biến động Parkinson/Garman–Klass.
2. **Nhóm 2 — Cấu trúc nến & Động lượng vi mô (Price Action & Momentum):** Z-score `log-return` trượt, tỷ lệ thân nến (`|Close - Open| / Range`), bất đối xứng râu trên/râu dưới (đo lực cản hay lực xả), số nến liên tiếp đi cùng một chiều, hiệu quả định hướng quá khứ (`Past Efficiency Ratio`).
3. **Nhóm 3 — Cường độ dòng hoạt động (Tick Volume Dynamics):** `Volume Ratio` (so với trung bình trượt quá khứ và so với mức trung vị cùng khung giờ trong ngày để khử tính mùa vụ), `Volume Z-score`, tương tác giữa đột biến volume và thân nến (phân kỳ volume–biên độ).
4. **Nhóm 4 — Ngữ cảnh thời gian theo chu kỳ (Temporal & Session Context):** Mã hóa chu kỳ `sin/cos` của giờ trong ngày, biến chỉ báo phiên Á / Âu / Mỹ / giao thoa Âu–Mỹ, thứ trong tuần.

- **Chọn lọc đặc trưng (chỉ fit trên `Train`):** Loại bỏ đặc trưng thừa có đa cộng tuyến cao (Spearman Correlation matrix / VIF), xếp hạng phi tuyến bằng **Mutual Information**, và đối chiếu hiệu quả trước/sau chọn lọc trên `Validation`.

#### Bước 5: Lộ trình mô hình hóa tăng tiến (5 cấp độ cải tiến có đối chứng)
Thay vì chạy rời rạc vài mô hình, dự án tổ chức thực nghiệm theo **thang cải tiến tuần tự**, chứng minh giá trị của từng kỹ thuật:
- **Cấp 0 — Statistical Rule Baseline:** Quy tắc ngưỡng đơn giản trên 1–2 đặc trưng cơ bản (ví dụ `|z_return|` hoặc `Range/ATR > k` tối ưu trên `Validation`).
- **Cấp 1 — Unsupervised Anomaly Baseline:** `Isolation Forest` và `LOF` (không dùng nhãn) để định lượng giá trị của việc học có giám sát.
- **Cấp 2 — Mô hình cơ sở dễ giải thích (Interpretable Models):**
  - `Decision Tree` (giới hạn độ sâu `max_depth` để rút trực tiếp bộ luật `IF–THEN` phục vụ diễn giải tri thức).
  - `Logistic Regression` (chuẩn hóa đặc trưng, phân tích chiều và độ lớn hệ số).
- **Cấp 3 — Mô hình phi tuyến & Đối chứng kỹ thuật xử lý mất cân bằng (Core Improvements):**
  - Huấn luyện `Random Forest` và `LightGBM` trên bộ đặc trưng đa cửa sổ đã chọn lọc.
  - **Thí nghiệm đối chứng xử lý mất cân bằng (strictly inside `Train`):** So sánh có hệ thống giữa (i) mặc định không cân bằng, (ii) **Cost-sensitive (`class_weight` / `scale_pos_weight`)**, và (iii) **Resampling (`RandomUnderSampler` / `SMOTE` chỉ fit trên tập huấn luyện)**.
  - **Hiệu chỉnh xác suất & Tối ưu ngưỡng:** Kiểm tra hiệu chỉnh xác suất (Platt Scaling / Isotonic Calibration trên `Val`) và tối ưu ngưỡng quyết định $\theta^*$ theo mục tiêu $F_2$-score (ưu tiên `Recall` gấp đôi `Precision`).
- **Cấp 4 — Hậu xử lý cấp sự kiện cho chuỗi thời gian (Time-Series Event Post-Processing):**
  - Áp dụng cơ chế **lọc cảnh báo chuỗi thời gian** (gom cụm cảnh báo liên tiếp bằng cửa sổ `cooldown` / kiểm tra xác nhận 2 mức ngưỡng xác suất) để giảm cảnh báo nhiễu lặp lại trong cùng một nhịp biến động, đo trực tiếp mức giảm `False Alarms / Week` trong khi giữ vững `Event Recall`.

---

## 5. Hệ thống tiêu chí đánh giá (2 cấp độ thuần Khai phá dữ liệu)

> **Nguyên tắc:** Không sử dụng `Accuracy` làm tiêu chí chính vì dữ liệu mất cân bằng nặng (dự đoán toàn bộ là "Bình thường" vẫn đạt Accuracy > 95% nhưng vô nghĩa).

| Cấp độ đánh giá | Chỉ số chính | Mục đích đo lường |
| :--- | :--- | :--- |
| **Cấp 1: Theo từng nến (Candle-level)** | `PR-AUC` *(ưu tiên số 1)*, `F2-score`, `Recall`, `Precision`, `Confusion Matrix`, `Brier Score` | Đo chất lượng phân tách lớp hiếm, cân bằng Recall/Precision và độ tin cậy của xác suất cảnh báo |
| **Cấp 2: Theo sự kiện chuỗi thời gian (Event-level)** | `Event Recall`, `False Alarms / Week`, `Detection Lead Time` (số nến trước điểm cực trị) | Đánh giá sát thực tế vận hành chuỗi thời gian: bắt được bao nhiêu % số cơn shock độc lập, báo nhầm bao nhiêu lần/tuần và cảnh báo sớm được bao lâu |
| **Kiểm chứng độ bền thời gian** | `Mean ± Std` trên **Expanding-Window Temporal CV** | Kiểm tra mô hình có bị sụt giảm hiệu năng do thay đổi chế độ biến động (Concept Drift) qua các năm hay không |

### 4 phân tích chuyên sâu bắt buộc sau thực nghiệm
1. **Ablation Study (Thí nghiệm loại trừ):**
   - Loại bỏ lần lượt từng trong 4 nhóm đặc trưng (Biến động đa cửa sổ, Cấu trúc nến, Tick Volume, Ngữ cảnh phiên) để định lượng đóng góp thật sự của từng nhóm vào `PR-AUC` và `F2`.
   - Đối chứng đóng góp của từng cải tiến ở Cấp 3–4 (xử lý mất cân bằng, tối ưu ngưỡng, hậu xử lý sự kiện).
2. **Slice Analysis (Phân tích lát cắt khó):**
   - Đánh giá hiệu năng theo **từng phiên giao dịch** (Á / Âu / Mỹ).
   - Đánh giá riêng trên lát cắt **nến vừa chớm biến động mạnh (Onset Slice)** để đo năng lực phân biệt *Shock thật tiếp diễn* với *Giật râu nhiễu giả*.
   - Đối chiếu tỷ lệ bắt trúng theo **từng cụm hình thái shock** tìm được ở Bước 3.
3. **Explainability (Giải thích mô hình):**
   - Trích xuất bộ luật `IF–THEN` tường minh từ `Decision Tree`.
   - Phân tích **SHAP** toàn cục (feature importance & chiều tác động) và cục bộ (giải thích lý do cảnh báo ở từng ca cụ thể) cho mô hình tốt nhất (`LightGBM` / `Random Forest`).
4. **Error Analysis (Phân tích lỗi cận cảnh):**
   - Vẽ biểu đồ nến cận cảnh 3–5 trường hợp điển hình trên tập `Test` (gồm cả **ca phát hiện sớm thành công**, **bỏ sót shock thật — FN**, và **báo động giả — FP**) để chỉ rõ nguyên nhân gốc và giới hạn tự nhiên của dữ liệu chỉ có `OHLCV`.

---

## 6. Cấu trúc Repo GitHub & Tính tái lập

Toàn bộ bảng số liệu và biểu đồ trong báo cáo đều được sinh trực tiếp từ mã nguồn với `random_seed` cố định; không chép số liệu thủ công.

```text
xauusd-shock-mining/
├── data/
│   ├── raw/                             # File XAUUSD M15 gốc từ Kaggle (chỉ đọc)
│   └── processed/                       # xauusd_clean.csv, xauusd_labeled.csv, features.csv
├── notebooks/
│   ├── 01_eda_and_stats.ipynb           # EDA, phân tích đuôi dày, theo phiên & kiểm định thống kê
│   ├── 02_unsupervised_mining.ipynb     # Phân cụm hình thái shock (K-Means/HC) & Isolation Forest/LOF
│   └── 03_explainability_and_errors.ipynb # SHAP, bộ luật Decision Tree, Slice & Error Analysis
├── src/
│   ├── config.py                        # Seed cố định, mốc chia thời gian, tham số chuẩn dùng chung
│   ├── data_prep.py                     # Đọc CSV (sep=';'), làm sạch, lọc 4–5 năm, gắn phiên & cuối tuần
│   ├── labeling.py                      # Gắn nhãn Forward-Window Shock (fit ngưỡng trên Train) & tách sự kiện
│   ├── unsupervised.py                  # Clustering hình thái shock & Unsupervised Anomaly Detection
│   ├── features.py                      # 4 nhóm đặc trưng nhân quả đa cửa sổ & chọn lọc đặc trưng
│   ├── models.py                        # Thang mô hình Cấp 0 -> Cấp 4 (Rule, Tree, LR, RF, LightGBM, Imbalance)
│   └── evaluate.py                      # Metric 2 cấp độ, Expanding-Window CV, Ablation & xuất biểu đồ
├── results/
│   ├── metrics/                         # Kết quả thô .csv / .json (CV folds, Test, Ablation, Slice)
│   └── figures/                         # Biểu đồ vector/sắc nét (.pdf / .png) dùng trực tiếp cho báo cáo
├── demo/                                # (Tùy chọn - Ngày 8–10) Giao diện mini xem lại timeline cảnh báo shock
├── docs/                                # Nhật ký nghiên cứu (research_log.md), báo cáo, slide bảo vệ
├── requirements.txt                     # Khóa phiên bản thư viện Python
└── README.md                            # Tổng quan dự án, cách tái lập & bảng kết quả thực nghiệm
```

---

## 7. Phân công 4 thành viên & Lộ trình 10 ngày

### Phân chia trách nhiệm (cân bằng 4 trụ cột Khai phá dữ liệu)
| Thành viên | Trụ cột phụ trách | File / Đầu ra bàn giao |
| :--- | :--- | :--- |
| **TV1** | **Tiền xử lý, EDA & Kiểm định thống kê:** Làm sạch XAUUSD M15, xác minh múi giờ & ranh giới cuối tuần, phân tích đuôi dày, ACF, heatmap theo phiên, chạy Mann–Whitney U + Effect Size + hiệu chỉnh đa kiểm định. | `config.py`, `data_prep.py`, `01_eda_and_stats.ipynb`, `xauusd_clean.csv` |
| **TV2** | **Gắn nhãn chuẩn & Khai phá không giám sát:** Cài công thức nhãn `Forward-Window Sustained Shock` (chống tautology, kiểm tra độ nhạy $H$ trên `Train/Val`); phân cụm hình thái shock (`K-Means` + `Hierarchical/GMM`); chạy mốc đối chiếu không giám sát (`Isolation Forest`, `LOF`). | `labeling.py`, `unsupervised.py`, `02_unsupervised_mining.ipynb`, `xauusd_labeled.csv` |
| **TV3** | **Đặc trưng đa cửa sổ, Chọn lọc & Baseline luật:** Xây dựng 4 nhóm đặc trưng nhân quả bất biến thang giá (16–20 biến), phân tích tương quan / VIF / Mutual Information, và cài **Cấp 0 (Rule Baseline)**. | `features.py`, phần Rule Baseline trong `models.py`, `features.csv` |
| **TV4** | **Mô hình mất cân bằng, Đánh giá 2 cấp độ & Giải thích:** Chạy thang mô hình Cấp 2–4 (`Decision Tree`, `Logistic Regression`, `RF`, `LightGBM`), đối chứng xử lý mất cân bằng + hiệu chỉnh xác suất + hậu xử lý sự kiện; chạy Expanding-Window CV, đánh giá 1 lần trên `Test`, Ablation, SHAP và Error Analysis. | `models.py`, `evaluate.py`, `03_explainability_and_errors.ipynb`, thư mục `results/` |

### Lộ trình 10 ngày (Ưu tiên lõi nghiên cứu trước – Demo sau)
- **Ngày 1–2 (Nền móng & Chốt nhãn):** Tải và kiểm tra file M15, làm sạch dữ liệu & chốt mốc chia thời gian (`TV1`); thiết kế, kiểm tra phân phối nhãn `Forward-Window Shock` trên `Train/Val` và chốt công thức chung toàn nhóm (`TV2`).
- **Ngày 3–4 (EDA, Khai phá không giám sát & Đặc trưng):** Hoàn tất EDA + kiểm định thống kê (`TV1`); chạy Clustering hình thái shock + `Isolation Forest` / `LOF` (`TV2`); hoàn thiện 4 nhóm đặc trưng nhân quả + chọn lọc đặc trưng + Rule Baseline (`TV3`); dựng bộ chấm điểm 2 cấp độ + khung Expanding-Window CV (`TV4`).
- **Ngày 5–6 (Lộ trình mô hình & Cải tiến):** Huấn luyện Cấp 2–4 trên `Train/Val`, chạy thí nghiệm đối chứng xử lý mất cân bằng, tối ưu ngưỡng $F_2$ và lọc hậu xử lý cấp sự kiện (`TV4` phối hợp `TV2` đối chiếu với kết quả không giám sát).
- **Ngày 7 (Rà soát rò rỉ, Chấm `Test`, Ablation & Error Analysis):** Cả nhóm kiểm tra chéo chống data leakage; mở khóa tập `Test` đánh giá đúng 1 lần; chạy **Ablation Study**, **Slice Analysis**, **SHAP** và phân tích 3–5 ca lỗi điển hình.
- **Ngày 8 (Biểu đồ & Demo tùy chọn):** Tự động xuất toàn bộ bảng và biểu đồ chuẩn báo cáo từ file `results/metrics/`. Chỉ làm màn hình demo gọn nhẹ trong `demo/` nếu toàn bộ lõi Ngày 1–7 đã chạy sạch 100%.
- **Ngày 9–10 (Báo cáo, README & Phản biện chéo):** Viết báo cáo bám đúng số liệu thực nghiệm, hoàn thiện `README.md` và slide thuyết trình; tổ chức hỏi vặn chéo giữa 4 thành viên.

### Quy tắc họp nhóm chống lạm dụng AI
- Mỗi buổi họp (20–30 phút), từng thành viên phải **tự giải thích chay bằng miệng** (không đọc văn bản AI): code của mình nhận đầu vào gì, công thức toán là gì, ra kết quả gì và ý nghĩa thực tế ra sao.
- Bất kỳ thuật toán, chỉ số hay thuật ngữ nào người phụ trách **không tự giải thích được** cho 3 người còn lại hiểu -> **đơn giản hóa hoặc loại bỏ khỏi báo cáo**.

---

## 8. Checklist khởi động Ngày 1 (Làm ngay sau khi họp nhóm)
- [ ] Chuẩn hóa repo GitHub theo cấu trúc thư mục ở Mục 6 và tạo `src/config.py` dùng chung.
- [ ] Tải file khung **M15** từ Kaggle (`novandraanugrah/xauusd-gold-price-historical-data-2004present`) vào `data/raw/`.
- [ ] Kiểm tra 5 thông tin nền của file M15 trước khi code:
  1. Dấu phân cách (`;` hay `,`) và tên cột chính xác.
  2. Mốc thời gian đầu tiên và cuối cùng thực tế trong file.
  3. Tổng số dòng, số dòng trùng timestamp và phân bố khoảng thiếu nến.
  4. Múi giờ của cột `Date` (kiểm tra giờ đóng/mở cửa cuối tuần).
  5. Chốt rõ mốc thời gian chia `Train / Validation / Test` và các fold của `Expanding-Window CV`.
- [ ] Mở file nhật ký thực nghiệm `docs/research_log.md` để ghi lại mọi quyết định chọn công thức, ngưỡng và kết quả chạy mỗi ngày.

---

## 9. Đóng góp dự kiến, Hạn chế & Hướng mở rộng

- **Đóng góp dự kiến:**
  1. Quy trình khai phá chuỗi thời gian tài chính chặt chẽ, chống rò rỉ tương lai, chống lỗi nhãn tự chứng minh và có khả năng tái lập hoàn toàn.
  2. Tri thức định lượng về biến động sốc trên XAUUSD: quy luật theo phiên có kiểm định thống kê, hệ phân loại hình thái shock bằng phân cụm không giám sát, bộ luật dễ giải thích từ `Decision Tree` và giải thích đóng góp đặc trưng bằng `SHAP`.
  3. Lộ trình cải tiến mô hình minh bạch qua 5 cấp độ, kết hợp đánh giá 2 tầng (Candle-level + Event-level) và kiểm chứng độ bền trước Concept Drift.
- **Hạn chế ở phiên bản 10 ngày:**
  - Chỉ khai thác dữ liệu giá–hoạt động `OHLCV` (`tick volume`), chưa tích hợp lịch tin vĩ mô (CPI, NFP, FOMC) hay biến liên thị trường (DXY, lợi suất trái phiếu Mỹ), nên các cú shock bất ngờ hoàn toàn không có tín hiệu tích lũy trước trên biểu đồ vẫn là giới hạn tự nhiên.
  - Dữ liệu khung M15 chưa phản ánh vi cấu trúc sổ lệnh (Order Book / Tick-by-tick).
- **Hướng mở rộng:**
  1. Bổ sung dữ liệu ngoại sinh (lịch công bố tin vĩ mô, chỉ số DXY, lợi suất US10Y) để tăng khả năng cảnh báo các shock thuần tin tức.
  2. Mở rộng kiểm định sang mô hình chuỗi thời gian chuyên sâu (1D-CNN / Temporal Fusion / Regime-Switching) và đánh giá khả năng tổng quát hóa đa khung thời gian (`M5`, `M15`, `H1`) hoặc đa tài sản (`EURUSD`, `BTCUSD`).
