# Báo cáo: Họ thuật toán DQN trên Atari Phoenix

**Môi trường:** `ALE/Phoenix-v5` · **Phạm vi:** DQN → Double → Dueling Double → +PER → +N-step
**Nền tảng:** Windows 11, RTX 3070 Ti (8 GB, CUDA), Python 3.13.1, torch 2.6.0+cu124, gymnasium 1.3.0, ale-py 0.12.0

> **Mức độ tin cậy của số liệu trong báo cáo này.** Các con số đến từ **các lần chạy
> ngắn (smoke, 3.000 environment steps)**. Chúng **xác nhận vận hành cơ bản** (chạy
> được đầu-cuối, không NaN, tạo đủ artifact) và **phục vụ kiểm tra hồi quy
> (regression)**; **không** thiết lập tính đúng đắn thuật toán đầy đủ hay hiệu năng.
> Tính đúng đắn của *một số bất biến thuật toán* được đảm bảo riêng bởi unit test
> (xem §5.2). Kết luận hiệu năng cần huấn luyện đầy đủ nhiều seed (§7, §8).

---

## 1. Tóm tắt & tiêu chí nghiệm thu

Mục tiêu là một pipeline **duy nhất, công bằng, tái lập được** để huấn luyện, đánh
giá và so sánh họ DQN trên Phoenix, chia hai giai đoạn: (1) cải tiến thuật toán
(Double, Dueling), (2) cải tiến replay/target (PER, N-step).

Thay vì liệt kê "đã hoàn thành N bài toán", báo cáo đánh giá theo **deliverable +
tiêu chí nghiệm thu** cụ thể:

| Deliverable | Tiêu chí nghiệm thu | Trạng thái |
| --- | --- | --- |
| Env Phoenix chuẩn hóa | 1 pipeline tiền xử lý; không double frameskip (có test) | ✅ |
| Random baseline | chạy N episode, lưu metrics/CSV/video | ✅ |
| Vanilla DQN | target 1-bước; unit test target khớp số tính tay | ✅ |
| Double DQN | tách chọn/đánh giá; unit test phân biệt với vanilla | ✅ |
| Dueling Double DQN | 2 nhánh V/A; test shape + kết hợp + gradient | ✅ |
| PER | sum tree; test thiên vị ưu tiên + trọng số IS | ✅ |
| N-step | return khớp số tính tay; test terminal/truncation/flush | ✅ |
| Đánh giá + video | greedy, seed cố định, CI bootstrap, video | ✅ |
| So sánh + ablation | bảng + biểu đồ, chạy cả 6 nấc thang | ✅ |
| Bộ test | `pytest` xanh; static checks sạch | ✅ 48 passed |

**Chưa đạt (theo thiết kế, để người dùng chạy):** huấn luyện đầy đủ, nhiều seed,
tinh chỉnh siêu tham số, kiểm định ý nghĩa thống kê (§7).

## 2. Câu hỏi nghiên cứu

1. Trên Phoenix, việc thêm lần lượt **Double DQN → Dueling → PER → N-step** có cải
   thiện *hiệu suất mẫu* và *điểm đánh giá* so với DQN gốc không?
2. Double/Dueling có làm giảm hiện tượng **đánh giá Q quá cao** (quan sát qua mean Q)
   như lý thuyết dự đoán không?
3. Thành phần nào trong ablation đóng góp nhiều nhất trên Phoenix?

> Báo cáo này xây dựng **phương pháp và hạ tầng** để trả lời các câu hỏi trên một
> cách công bằng, và trình bày kết quả *smoke* như bằng chứng vận hành. Trả lời
> định lượng đầy đủ nằm ở giai đoạn huấn luyện đầy đủ.

## 3. Phương pháp

### 3.1 Môi trường & tiền xử lý
`ALE/Phoenix-v5`, hành động `Discrete(8)` (đọc từ `env.action_space.n`, không
hardcode). Pipeline (một nguồn duy nhất tại [src/envs/phoenix.py](../src/envs/phoenix.py)):

```
env gốc frameskip=1  →  AtariPreprocessing(grayscale, 84×84, frame_skip=4, noop_max=30)
  →  FrameStackObservation(4)  →  obs (4,84,84) uint8
  →  RecordEpisodeStatistics (điểm gốc)  →  [chỉ train] TransformReward(sign)
```
- **Không double frameskip:** v5 mặc định skip 4; ta ép env gốc `frameskip=1` và để
  `AtariPreprocessing` sở hữu skip duy nhất, kèm `assert _frameskip == 1`.
- **Sticky actions** p=0.25 theo giao thức ALE (Machado et al. 2018) [6].
- **Reward clipping** kiểu `sign` chỉ khi train; thống kê episode và eval dùng điểm gốc.

### 3.2 Các thuật toán (kèm công thức & tham chiếu)
Một agent duy nhất ([src/agents/dqn_agent.py](../src/agents/dqn_agent.py)), hành vi
bật/tắt qua config → so sánh công bằng, không nhân bản trainer.

- **DQN** [1]: `y = r + γ(1−terminated)·max_a Q_target(s',a)`, loss Huber, target
  trong `no_grad`; target net không nằm trong optimizer (không có gradient).
- **Double DQN** [2]: `a*=argmax_a Q_online(s',a)`, `y=r+γ(1−terminated)·Q_target(s',a*)`
  — giảm đánh giá quá cao.
- **Dueling** [3]: `Q(s,a)=V(s)+A(s,a)−mean_a A(s,a)` (mean theo chiều action, từng mẫu).
- **PER** [4] (biến thể tỉ lệ): `P(i)=p_i^α/Σp^α`, `w_i=(N·P(i))^{−β}` chuẩn hóa theo
  max batch, `p_i=|δ_i|+ε`; sum tree O(log N).
- **N-step** [7, Ch. 7]: `R_t^{(n)}=Σ_{k=0}^{n−1}γ^k r_{t+k}`,
  `y=R_t^{(n)}+γ^n(1−terminated)Q_target(s_{t+n},a*)`.
- Sự kết hợp đầy đủ là một **"mini-Rainbow"** [5].

### 3.3 Mạng Q
Nature-CNN [1] (Conv 32/64/64 → 512 → n_actions); kích thước flatten **suy ra tự
động** bằng tensor giả (không hardcode). Ảnh uint8 được chuẩn hóa /255 trong mạng.

## 4. Siêu tham số (baseline tham khảo)

Các giá trị dưới đây là **một baseline tham khảo hợp lý cho Atari**, *không phải*
bản sao chính xác của DQN gốc [1] (ví dụ [1] dùng replay 1M và RMSProp; ta dùng
replay 100k và Adam lr 1e-4 để phù hợp RAM/khung thời gian). Mọi giá trị đọc từ
[configs/phoenix/base.yaml](../configs/phoenix/base.yaml).

| Nhóm | Tham số | Giá trị | Ghi chú / khác biệt với [1] |
| --- | --- | --- | --- |
| Env | frame_stack / screen | 4 / 84×84 | chuẩn |
| Env | sticky action p | 0.25 | v5/ALE [6]; [1] không có |
| Env | reward clip | sign (chỉ train) | như [1] |
| Optim | optimizer / lr | Adam / 1e-4 | [1] dùng RMSProp |
| Optim | batch size | 32 | như [1] |
| Optim | γ | 0.99 | như [1] |
| Optim | grad clip (norm) | 10.0 | biến thể ổn định |
| Replay | capacity | 100.000 | [1] dùng 1.000.000 (giảm để vừa RAM) |
| Replay | learning_starts | 20.000 | tương tự |
| Update | train_frequency | 4 env steps | như [1] |
| Update | target_update | 10.000 env steps | như [1] |
| ε-greedy | start→end / decay | 1.0→0.01 / 1.000.000 env steps | tương tự |
| PER | α / β(start→end) / ε | 0.6 / 0.4→1.0 / 1e-6 | như [4] |
| N-step | n | 3 | như [5] |
| Ngân sách | total_timesteps | 10.000.000 env steps | xem §5.3 về đơn vị |

## 5. Giao thức thí nghiệm & đánh giá

### 5.1 Tính công bằng
Mọi run dùng chung (qua hệ config): env ID, tiền xử lý, frameskip, sticky, không
gian action, chính sách reward-clip, ngân sách, giao thức eval, quy tắc chọn
checkpoint (`final.pt`) và tập seed. Chỉ khác cờ thuật toán/buffer.

### 5.2 Điều gì được đảm bảo bởi test (khác với "smoke")
- **Unit test** kiểm chứng *bất biến thuật toán* bằng số tính tay: target
  vanilla/double/terminal/n-step, kết hợp dueling `mean_a(Q−V)≈0`, return n-step
  `1+0.9·2+0.9²·3=5.23`, thiên vị lấy mẫu PER, chuẩn hóa trọng số IS, đồng bộ
  target, không double frameskip. → **48 test, tất cả pass.**
- **Smoke run** chỉ xác nhận: chạy đầu-cuối, không NaN/Inf, tham số thay đổi,
  artifact được ghi. Đây là **kiểm tra vận hành + hồi quy**, *không* phải bằng chứng
  hiệu năng.

### 5.3 Đơn vị ngân sách (quan trọng)
`total_timesteps` = số **environment steps** = số *quyết định của agent* **sau**
`frame_skip=4`, **không** phải "ALE frame" thô. Quy đổi: `1 env step ≈ 4 ALE frames`
(chưa tính noop khi reset). Do đó mặc định **10M env steps ≈ 40M ALE frames**. Mọi
tham số `*_steps`, `*_frequency`, `*_interval` trong config đều tính theo env steps
(các khóa config đã đổi tên từ `*_frames` → `*_steps` cho nhất quán).

### 5.4 Giao thức đánh giá đáng tin cậy (khuyến nghị cho báo cáo hiệu năng)
- Chính sách **greedy** (không ε), env riêng, **điểm gốc** (không clip).
- **≥ 3–5 seed huấn luyện**; **30–100 episode eval / checkpoint** với **seed eval
  cố định**.
- Báo cáo **mean + khoảng tin cậy 95% (bootstrap)**, **median/min/max/std**,
  **n_episodes**, **seed eval**, **số seed train**.
- **Random baseline chỉ là sanity check**, không phải mốc hiệu năng.
- Hiệu suất mẫu: AUC của đường eval-return theo env steps, hoặc số bước đạt ngưỡng.

Bảng §7.2 được sinh bằng đúng giao thức này (script [src/eval_table.py](../src/eval_table.py)).

## 6. Kiến trúc hệ thống

```
Env Phoenix → Atari preprocessing → frame stack → (N-step acc) →
Replay (uniform | PER/sum-tree) → sample Batch(+IS weights) →
Q-net (plain | dueling) → ε-greedy / target (1-step|double, no_grad) →
Huber × IS-weight → Adam + grad clip → (cập nhật priority) →
đồng bộ target cứng → eval greedy (CI) → CSV/TensorBoard + checkpoints
```

## 7. Kết quả

### 7.1 Nguồn gốc số liệu (provenance)
- **Ngày chạy:** 2026-07-12 · **Thiết bị:** `cuda` (RTX 3070 Ti) · **Seed train:** 42
  · **Ngân sách:** 3.000 env steps/run (smoke).
- **Lệnh tái tạo (chính xác):**
  ```bash
  python -m src.ablation  --smoke --no-progress --output-dir outputs/phoenix --random-episodes 30
  python -m src.compare   --runs outputs/phoenix
  python -m src.eval_table --runs outputs/phoenix --episodes 30 --eval-seed 100000
  ```
- **Artifact:** `outputs/phoenix/phoenix_<tên>_seed42/` (6 run) + `outputs/phoenix/comparison/`.
- **Thời gian chạy:** ablation 6 run ≈ **82 s** (train/run: dqn 16.2s · double 11.3s ·
  dueling 10.8s · per 11.0s · per+nstep 10.4s · random 19.4s); eval_table 30ep×6 ≈ **190 s**.

Bảng dưới đây **sinh trực tiếp từ script**, không nhập tay.

### 7.1a Chẩn đoán huấn luyện (`src/compare.py`)
Nguồn: `outputs/phoenix/comparison/results.csv`. Đây là các chỉ số *chẩn đoán trong
lúc train* (không phải điểm eval tin cậy — eval trong lúc train chỉ n=2, xem §7.2).

| Thuật toán | Env steps | Mean Q | Max Q | TD loss | FPS | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dqn | 3000 | 0.318 | 1.262 | 0.0189 | 527 | 16.2 |
| double_dqn | 3000 | 0.178 | 1.081 | 0.0173 | 540 | 11.3 |
| dueling_double_dqn | 3000 | 0.134 | 0.946 | 0.0133 | 484 | 10.8 |
| dueling_double_dqn_per | 3000 | 0.677 | 3.704 | 0.0064 | 468 | 11.0 |
| dueling_double_dqn_per_nstep3 | 3000 | 0.838 | 2.824 | 0.0154 | 467 | 10.4 |
| random | 0 | — | — | — | — | 19.4 |

*(mean_q/max_q chỉ để quan sát; ở mức smoke chưa thể dùng để kết luận về
overestimation — cần train dài hơn để so sánh.)*

### 7.2 Bảng đánh giá theo giao thức (`src/eval_table.py`)
Greedy, **30 episode/run**, **seed eval = 100000** cố định, **CI bootstrap 95%** của
trung bình. Nguồn: `outputs/phoenix/comparison/evaluation_table.csv`.

| Thuật toán | Seed train | Eval eps | Seed eval | Mean [95% CI] | Median | Min | Max | Std |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| dqn | 1 | 30 | 100000 | 80.0 [63.3, 100.7] | 60 | 40 | 280 | 54.2 |
| double_dqn | 1 | 30 | 100000 | 128.7 [82.0, 198.7] | 80 | 60 | 900 | 165.6 |
| dueling_double_dqn | 1 | 30 | 100000 | 115.3 [98.0, 138.0] | 100 | 80 | 360 | 56.5 |
| dueling_double_dqn_per | 1 | 30 | 100000 | 207.3 [176.0, 240.7] | 180 | 100 | 400 | 90.7 |
| dueling_double_dqn_per_nstep3 | 1 | 30 | 100000 | 193.3 [149.3, 240.0] | 180 | 60 | 480 | 127.5 |
| **random** *(sanity check)* | 1 | 30 | 100000 | 739.3 [551.7, 954.3] | 480 | 140 | 2300 | 560.3 |

### 7.3 Diễn giải (đọc đúng mức)
- Đây là checkpoint **3.000 env steps** (chỉ ~2.500 lần cập nhật, ε còn cao) → các
  agent **gần như chưa học**. Vì vậy **không** kết luận thứ hạng thuật toán từ bảng
  này.
- Random "cao điểm" chỉ vì Phoenix dễ ăn điểm khi bắn ngẫu nhiên; đây là **sanity
  check**, không phải mốc hiệu năng.
- Các khoảng tin cậy 95% ở đây **rộng và chồng nhau** → chưa có khác biệt có ý
  nghĩa, đúng như kỳ vọng ở mức smoke.
- Biểu đồ: [outputs/phoenix/comparison/](../outputs/phoenix/comparison/) (train
  return, smoothed, TD loss, mean Q, episode length, eval-return).

## 8. Giới hạn

- **Mới ở mức smoke** (3.000 env steps) → chưa hội tụ; số liệu chỉ mang tính vận hành.
- **Một seed train** trong ablation hiện tại (hạ tầng hỗ trợ nhiều seed, chưa chạy).
- **Số episode eval nhỏ** ở smoke → CI rất rộng; báo cáo hiệu năng cần 30–100 ep.
- **Chưa tinh chỉnh siêu tham số**; đang dùng *baseline tham khảo*, không tối ưu.
- **Chưa kiểm định ý nghĩa thống kê** giữa các biến thể.
- **Checkpoint chỉ phục vụ đánh giá / tái sử dụng trọng số.** Hiện **chưa hỗ trợ
  tiếp tục huấn luyện (resume)**: `agent.load()` khôi phục online/target/optimizer/
  learn_step nhưng vòng train **không** khôi phục nội dung replay buffer, trạng thái
  RNG, hàng đợi N-step, hay `global_step`. Resume đúng nghĩa là hạng mục tương lai.
- **Video** từ checkpoint smoke (agent chơi yếu) — đã ghi rõ.
- **Bộ nhớ replay:** obs+next_obs uint8 ≈ 5,6 GB / 100k với (4,84,84); dung lượng
  lớn cần dư RAM.

## 9. Kết luận

Đã xây dựng một **hạ tầng nghiên cứu hoàn chỉnh, có kiểm thử** cho họ DQN trên
Phoenix, với thiết kế đảm bảo **so sánh công bằng** và **tái lập**. Ở mức hiện tại,
báo cáo **thiết lập được:** (a) pipeline vận hành đầu-cuối cho cả 6 biến thể trên
GPU; (b) tính đúng của *các bất biến thuật toán trọng yếu* qua 48 unit/smoke test;
(c) giao thức đánh giá đáng tin cậy (greedy, seed cố định, CI bootstrap). Báo cáo
**chưa thiết lập** kết luận hiệu năng — việc này cần huấn luyện đầy đủ nhiều seed
theo §5.4. Hướng tiếp theo: chạy ablation 5–10M env steps × {42,123,2026}, rồi
sinh lại bảng §7.2 và biểu đồ.

## 10. Tài liệu tham khảo

1. Mnih et al. (2015). *Human-level control through deep reinforcement learning.*
   Nature 518. — DQN, Nature-CNN.
2. van Hasselt, Guez, Silver (2016). *Deep Reinforcement Learning with Double
   Q-learning.* AAAI.
3. Wang et al. (2016). *Dueling Network Architectures for Deep RL.* ICML.
4. Schaul et al. (2016). *Prioritized Experience Replay.* ICLR.
5. Hessel et al. (2018). *Rainbow: Combining Improvements in Deep RL.* AAAI.
6. Machado et al. (2018). *Revisiting the Arcade Learning Environment.* JAIR. —
   sticky actions & giao thức đánh giá. (ALE gốc: Bellemare et al. 2013, JAIR.)
7. Sutton & Barto (2018). *Reinforcement Learning: An Introduction* (2nd ed.),
   Ch. 7 — n-step bootstrapping.

---

## Phụ lục A — Thay đổi theo file (tóm tắt)

Tất cả file **tạo mới** (repo ban đầu rỗng ⇒ không ảnh hưởng tương thích ngược).
Nhóm chính: `src/config.py` (config), `src/envs/phoenix.py` (env),
`src/networks/q_network.py` (mạng), `src/buffers/*` (replay uniform + sum_tree +
prioritized + nstep), `src/agents/*` (random + dqn_agent), `src/train.py`,
`src/evaluate.py`, `src/compare.py`, `src/eval_table.py`, `src/ablation.py`,
`src/random_baseline.py`, `src/utils/*`, `configs/phoenix/*.yaml`, `tests/*` (8 file,
48 test). Chi tiết đầy đủ: [PHOENIX_IMPLEMENTATION_LOG.md](PHOENIX_IMPLEMENTATION_LOG.md).

## Phụ lục B — Lỗi đã gặp & cách xử lý (tóm tắt)

| Lỗi | Nguyên nhân | Xử lý |
| --- | --- | --- |
| `DependencyNotInstalled: MoviePy` | video gymnasium cần moviepy | cài moviepy |
| Gradient advantage = 0 trong test | `Σ_a(A−mean A)=0` (đúng toán) | sửa test dùng loss bất đối xứng |
| ε lệch float ở đầu mút | dấu phẩy động | short-circuit giá trị đầu/cuối |
| 2 test N-step fail | nhầm chỉ số tuple (`steps` index 6) | sửa chỉ số test (logic vốn đúng) |
| `np.trapz` deprecate (numpy 2) | đổi tên API | dùng `np.trapezoid` |
| Thiếu `tabulate` | `to_markdown` cần tabulate | cài tabulate |

## Phụ lục C — Bản giải thích chi tiết từng bước

Xem [GIAI_THICH_CHI_TIET_CAC_BUOC_VI.md](GIAI_THICH_CHI_TIET_CAC_BUOC_VI.md) để có
tường thuật đầy đủ theo thứ tự triển khai (mục tiêu → code → test → lỗi → xử lý).
