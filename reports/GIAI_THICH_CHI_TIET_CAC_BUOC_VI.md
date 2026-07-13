# Giải thích chi tiết các bước triển khai — Phoenix RL (Tiếng Việt)

Tài liệu này kể lại **toàn bộ quá trình xây dựng** hệ thống huấn luyện DQN cho
môi trường `ALE/Phoenix-v5`, theo đúng thứ tự đã làm: mỗi bước *mục tiêu là gì*,
*đã triển khai ra sao*, *chạy kiểm thử thế nào*, *gặp lỗi gì và xử lý ra sao*, và
*quyết định đi tiếp*. Mục đích là để bạn (hoặc người chấm) đọc và hiểu được lý do
đằng sau từng lựa chọn kỹ thuật, không chỉ là danh sách file.

> ⚠️ **Về các con số kết quả:** tất cả số liệu bên dưới đến từ **smoke run (chạy
> ngắn 3.000 environment steps)**, dùng để **xác nhận vận hành cơ bản** (chạy
> đầu-cuối, không NaN, tạo đủ artifact) và **kiểm tra hồi quy**. Chúng **không phải**
> kết quả hiệu năng, và **không** đủ để kết luận tính đúng đắn thuật toán (điều đó do
> unit test đảm nhiệm riêng). *Environment step* = 1 quyết định của agent **sau**
> `frame_skip=4`, nên 10M env steps ≈ 40M ALE frames. Huấn luyện đầy đủ để bạn tự
> chạy bằng các lệnh ở cuối tài liệu.

---

## 0. Bối cảnh & khảo sát ban đầu

**Mục tiêu:** hiểu môi trường Phoenix và tình trạng repo trước khi viết code.

**Đã làm:**
- Đọc tài liệu Farama ALE về Phoenix. Các thông tin quan trọng thu được:
  - ID: `ALE/Phoenix-v5`; không gian hành động mặc định **Discrete(8)**
    (NOOP, FIRE, RIGHT, LEFT, DOWN, RIGHTFIRE, LEFTFIRE, DOWNFIRE); đầy đủ là 18.
  - Quan sát gốc `(210, 160, 3)` uint8.
  - **Mặc định v5: `frameskip=4`, `repeat_action_probability=0.25`** (sticky action).
  - → Đây chính là **bẫy double frameskip**: nếu ta lại bọc thêm một wrapper skip 4
    thì tổng skip thành 16 (sai lệch hoàn toàn).
- Khảo sát máy: thư mục `c:\project\REL301m` **rỗng hoàn toàn** (không git, không
  code, không file phụ thuộc). Máy có sẵn Python 3.8 và **3.13**, GPU **RTX 3070 Ti
  (8 GB, CUDA 12.x)**, nhưng **chưa có torch/gymnasium/ale-py**.

**Kết quả / quyết định:** vì repo rỗng nên xây mới toàn bộ với kiến trúc sạch,
dễ mở rộng. Chọn Python 3.13 (mới, hỗ trợ tốt) trong một `.venv` riêng.

**File tạo:** [docs/PHOENIX_IMPLEMENTATION_PLAN.md](../docs/PHOENIX_IMPLEMENTATION_PLAN.md)
(bản kế hoạch), [reports/PHOENIX_IMPLEMENTATION_LOG.md](PHOENIX_IMPLEMENTATION_LOG.md)
(nhật ký).

---

## Thiết lập môi trường (điều kiện tiên quyết)

**Đã làm:**
1. Tạo venv: `py -3.13 -m venv .venv` → Python 3.13.1, pip 24.3.1.
2. Cài **torch bản CUDA**: `pip install torch --index-url https://download.pytorch.org/whl/cu124`.
3. Cài phần còn lại: gymnasium, ale-py, opencv, numpy, tensorboard, matplotlib,
   pandas, imageio(+ffmpeg), tqdm, pytest (sau này thêm `moviepy`, `tabulate`, `ruff`).

**Kết quả kiểm thử (rất quan trọng — xác nhận GPU):**
```
torch 2.6.0+cu124   cuda available: True   device: NVIDIA GeForce RTX 3070 Ti
gymnasium 1.3.0     ale_py 0.12.0          numpy 2.2.6   cv2 5.0.0
```
Dựng thử môi trường Phoenix: `obs (4,84,84) uint8`, `n_actions 8`,
`base frameskip 1` (KHÔNG double skip), `terminated/truncated` đúng kiểu `bool`.

---

## Task 1 — Chuẩn hóa môi trường Phoenix

**Mục tiêu:** một module *duy nhất* dựng môi trường, để mọi thuật toán dùng chung
một pipeline tiền xử lý → so sánh mới công bằng.

**Đã triển khai** ([src/envs/phoenix.py](../src/envs/phoenix.py)):
- Dựng env gốc với **`frameskip=1`** rồi để `AtariPreprocessing(frame_skip=4)` lo
  việc skip. Thứ tự wrapper:
  ```
  gym.make("ALE/Phoenix-v5", frameskip=1, repeat_action_probability=0.25, ...)
    → (RecordVideo tùy chọn, ghi frame gốc)
    → AtariPreprocessing (grayscale, resize 84×84, skip 4, noop_max=30)
    → FrameStackObservation(4)                → obs (4,84,84) uint8
    → RecordEpisodeStatistics                 (ghi ĐIỂM GỐC)
    → [chỉ khi train] TransformReward(sign)   (reward clipping)
  ```
- **Chốt chặn double frameskip:** kiểm tra `assert env.unwrapped._frameskip == 1`.
- **Không hardcode số action:** đọc `env.action_space.n`.
- **Reward clipping chỉ khi train**, còn thống kê episode và lúc eval luôn dùng
  điểm gốc. Env eval là *một instance riêng*, không đụng vào env train.

**Kiểm thử** ([tests/test_env.py](../tests/test_env.py) — 7 test):
tạo/reset, kiểu & shape của step, số action đọc từ env, **không double frameskip**,
cùng seed cho reset tái lập, env eval không ảnh hưởng env train, clip chỉ khi train.
→ **7 passed in 1.43s.**

**Lỗi gặp:** không.
**Quyết định:** đi tiếp Task 2.

---

## Task 2 — Random Agent (baseline dưới)

**Mục tiêu:** chứng minh môi trường + vòng đánh giá + logging + ghi video chạy đúng
*trước khi* có học.

**Đã triển khai:**
- [src/agents/random_agent.py](../src/agents/random_agent.py): chọn
  `action_space.sample()`.
- [src/evaluation.py](../src/evaluation.py): hàm dùng chung `run_episodes`,
  `aggregate_metrics` (mean/std/median/min/max/best/worst/length), lưu CSV/JSON.
- [src/random_baseline.py](../src/random_baseline.py): CLI chạy N episode, lưu
  `metrics.json`, `episodes.csv`, `videos/`.

**Kiểm thử (chạy thực):** `python -m src.random_baseline --episodes 3 --record-video`
→ mean **393.3** (min 280 / max 460), video `rl-video-episode-0.mp4` được tạo.

**Lỗi gặp & xử lý:**
- `DependencyNotInstalled: MoviePy` khi ghi video → **cài `moviepy`** (thêm vào
  requirements). Sau đó video xuất bình thường.

**Quyết định:** đi tiếp Task 3.

---

## Task 3 — Hạ tầng dùng chung cho DQN

**Mục tiêu:** xây các thành phần lõi *một lần*, để các thuật toán sau tái sử dụng
thay vì copy code.

**Đã triển khai:**
- **Mạng Q** ([src/networks/q_network.py](../src/networks/q_network.py)):
  - `NatureCNN` (Conv 32/64/64 → Flatten). **Kích thước flatten được suy ra tự
    động** bằng một tensor giả (không hardcode 3136).
  - `QNetwork` (đầu phẳng) và `DuelingQNetwork` (nhánh Value + Advantage).
  - Ảnh uint8 được **chia 255 ngay trong mạng** → buffer giữ uint8 tiết kiệm bộ nhớ.
- **Replay buffer** ([src/buffers/replay_buffer.py](../src/buffers/replay_buffer.py)):
  lưu uint8, chỉ mục vòng (circular), **mặt nạ bootstrap dùng `terminated`** (còn
  `truncated` vẫn bootstrap), trả về `Batch` thống nhất.
- **Lịch tuyến tính** ([src/utils/schedules.py](../src/utils/schedules.py)) cho ε và β.
- **Checkpoint** ([src/utils/checkpoint.py](../src/utils/checkpoint.py)),
  **device/seeding/logger/metadata** trong [src/utils/](../src/utils/).
- **Agent cấu hình được** ([src/agents/dqn_agent.py](../src/agents/dqn_agent.py)):
  online/target net, ε-greedy, `compute_target` (đã tổng quát: cờ double + `γ^n`),
  loss Huber × trọng số IS, cắt gradient, đồng bộ target, save/load. **Target luôn
  tính trong `no_grad` và không bao giờ nằm trong optimizer** → không có gradient
  chảy vào target.

**Kiểm thử:**
- [tests/test_network.py](../tests/test_network.py) (7), [test_replay_buffer.py](../tests/test_replay_buffer.py) (4),
  [test_schedules.py](../tests/test_schedules.py) (4), [test_checkpoint.py](../tests/test_checkpoint.py) (4).

**Lỗi gặp & xử lý (2 lỗi, đều là lỗi test — code đúng):**
1. **Gradient nhánh advantage = 0.** Test ban đầu lấy `Q.sum()` làm loss. Nhưng
   `Σ_a (A − mean_a A) = 0` nên khi cộng đều mọi action, gradient vào advantage bị
   triệt tiêu — *đúng về toán học, không phải bug*. → Sửa test dùng loss bất đối
   xứng (thêm `Q[:,0]`), khi đó cả hai nhánh đều có gradient.
2. **Sai số dấu phẩy động ở đầu mút lịch ε:** `linear_schedule(...)` trả
   `0.01000…009 ≠ 0.01`. → Sửa hàm để trả *chính xác* giá trị đầu/cuối khi
   `step` ngoài khoảng.

→ Sau khi sửa: **15 test (network+buffer+schedule) passed.**

**Quyết định:** đi tiếp Task 4.

---

## Task 4 — Vanilla DQN + vòng huấn luyện

**Mục tiêu:** DQN cơ bản chạy được đầu-cuối.

**Công thức target:**
```
y = r + γ (1 − terminated) · max_a Q_target(s', a)
L = Huber( Q_online(s,a) , y )
```

**Đã triển khai** ([src/train.py](../src/train.py)): vòng lặp thống nhất — rollout
ε-greedy → lưu transition → train mỗi `train_frequency` bước → đồng bộ target cứng
mỗi `target_update_frequency` → log/eval/checkpoint định kỳ. Xuất đầy đủ:
`config.yaml`, `metrics.csv`, `evaluation.csv`, `summary.json`,
`runtime_metadata.json`, TensorBoard, và các checkpoint. **Buffer PER và bộ N-step
được nạp "lười" (lazy import)** nên vòng lặp không phải viết lại khi thêm chúng.

**Kiểm thử:**
- [tests/test_dqn_targets.py](../tests/test_dqn_targets.py): thay mạng bằng "mạng
  hằng số" để target xác định hoàn toàn, đối chiếu số tính tay — target vanilla
  `y=r+γ·max Q_target`, mặt nạ terminal `y=r`, số mũ n-step `γ^3`, target không có
  gradient.
- **Smoke train thực:** 4.000 bước trên **GPU trong 13,2s**, loss 0.004 (hữu hạn),
  eval chạy, checkpoint + toàn bộ artifact được ghi, **không NaN**.

**Quyết định:** đi tiếp Task 5.

---

## Task 5 — Double DQN

**Mục tiêu:** giảm hiện tượng đánh giá Q quá cao (overestimation).

**Công thức:**
```
a* = argmax_a Q_online(s', a)          (online chọn action)
y  = r + γ (1 − terminated) · Q_target(s', a*)   (target đánh giá action)
```

**Đã triển khai:** *không* viết trainer mới — chỉ thêm một nhánh trong
`DQNAgent.compute_target` dựa vào cờ `algorithm.double_dqn` (bật qua config
[double_dqn.yaml](../configs/phoenix/double_dqn.yaml)).

**Kiểm thử — chứng minh khác biệt bằng số tính tay:** cho
`Q_online=[.1,.2,.9]` (argmax = 2) và `Q_target=[.5,.7,.3]` (argmax = 1):
- Vanilla dùng `max Q_target = 0.7`.
- Double dùng `Q_target[argmax Q_online] = Q_target[2] = 0.3`.
- Test khẳng định *hai giá trị khác nhau* đúng như lý thuyết.
- Smoke train 2.500 bước: loss 0.0124 hữu hạn.

**Quyết định:** đi tiếp Task 6.

---

## Task 6 — Dueling Double DQN

**Mục tiêu:** tách giá trị trạng thái và lợi thế hành động.

**Kiến trúc & công thức:**
```
V(s)  : [B, 1]          A(s,a) : [B, num_actions]
Q(s,a) = V(s) + A(s,a) − mean_a A(s,a)     (trừ trung bình theo CHIỀU ACTION, từng mẫu)
```
Cụ thể: `advantage.mean(dim=1, keepdim=True)` — **không** lấy trung bình toàn batch.

**Đã triển khai:** `DuelingQNetwork` được chọn qua cờ `algorithm.dueling`; dùng
chung feature extractor với DQN thường.

**Kiểm thử:** shape của output/value/advantage; kiểm chứng `mean_a(Q−V) ≈ 0`;
gradient chảy vào **cả hai** nhánh; save/load; target double vẫn đúng. Smoke train
2.500 bước: loss 0.0095 hữu hạn. **Toàn bộ suite tới đây: 32 passed.**

**Quyết định:** đi tiếp Task 7.

---

## Task 7 — Script so sánh Giai đoạn 1

**Mục tiêu:** so sánh công bằng và vẽ biểu đồ.

**Đã triển khai** ([src/compare.py](../src/compare.py)): tự tìm các thư mục run (có
`summary.json`), gộp theo thuật toán (và theo seed nếu nhiều seed), xuất **bảng
kết quả** (CSV + Markdown) và **6 biểu đồ** (train return, smoothed, TD loss,
mean Q, episode length, eval-return có dải sai số). Bảng màu thân thiện với người
mù màu; hiệu suất mẫu (sample efficiency) qua **AUC** của đường eval-return.

**Kiểm thử:** chạy trên các run smoke → in bảng, ghi `results.csv/md` + 6 PNG.
AUC đúng là `NaN` khi có <2 điểm eval.

**Lỗi gặp & xử lý:**
- Thiếu `tabulate` cho `to_markdown` → **cài `tabulate`**.
- `np.trapz` bị deprecate ở numpy 2 → dùng `np.trapezoid` khi có.

**Quyết định:** đi tiếp Task 8.

---

## Task 8 — Prioritized Experience Replay (PER)

**Mục tiêu:** ưu tiên lấy mẫu các transition có TD error lớn.

**Công thức:**
```
P(i) = p_i^α / Σ_k p_k^α          (xác suất lấy mẫu)
w_i  = (N · P(i))^(−β)            (trọng số importance-sampling)
w_i  = w_i / max(w)               (chuẩn hóa theo batch)
p_i  = |δ_i| + ε                  (cập nhật ưu tiên từ TD error)
```

**Đã triển khai:**
- **Sum tree** ([src/buffers/sum_tree.py](../src/buffers/sum_tree.py)): cây tổng
  dạng mảng, lấy mẫu O(log N), lá chứa `priority^α`.
- **PER buffer** ([src/buffers/prioritized.py](../src/buffers/prioritized.py)):
  kế thừa buffer uniform; lấy mẫu phân tầng (stratified) theo tỉ lệ; trọng số IS
  chuẩn hóa theo max của batch (đúng đặc tả); transition mới nhận **ưu tiên max**;
  `update_priorities` chặn không cho ưu tiên = 0 (sàn ε). Agent đã sẵn truyền
  `|δ|+ε` và nhân trọng số IS vào loss; trainer đã anneal β.

**Kiểm thử** ([tests/test_per.py](../tests/test_per.py) — 8 test): sum tree
total/find/update; **ưu tiên cao được lấy nhiều hơn hẳn**; index hợp lệ; trọng số
∈ (0,1] và max = 1; β làm giãn trọng số; cập nhật không bao giờ = 0; mới = max;
wrap-around nhất quán. Smoke train (Dueling Double + PER): β anneal 0.4006→0.4015,
loss hữu hạn. **8 passed.**

**Quyết định:** đi tiếp Task 9.

---

## Task 9 — N-step Learning

**Mục tiêu:** dùng nhiều reward liên tiếp để lan tín hiệu nhanh hơn.

**Công thức:**
```
R_t^(n) = r_t + γ r_{t+1} + … + γ^{n−1} r_{t+n−1}
y       = R_t^(n) + γ^n (1 − terminated) · Q_target(s_{t+n}, a*)
```

**Đã triển khai** ([src/buffers/nstep.py](../src/buffers/nstep.py)): bộ tích lũy
theo episode, phát ra `(s_t, a_t, R^(n), s_{t+n}, terminated_n, truncated_n,
n_thực)`. Nếu gặp terminal trong cửa sổ thì **dừng sớm** (đặt mặt nạ, `n_thực < n`);
`truncated` **giữ bootstrap** (mặt nạ chỉ dùng `terminated`). **Flush** khi kết
thúc episode để không mất transition đuôi. Agent tự dùng `γ^n_thực` cho từng mẫu.

**Kiểm thử** ([tests/test_nstep.py](../tests/test_nstep.py) — 8 test): giá trị tính
tay `1+0.9·2+0.9²·3 = 5.23`; `n=1` ≡ one-step; terminal đúng ở bước n; episode ngắn
hơn n; mặt nạ khi truncation; flush làm rỗng; next-state = t+n; số mũ 4 bước
`1+.5+.25+.125`.

**Lỗi gặp & xử lý:**
- 2 test fail do **mình dùng nhầm chỉ số tuple**: `steps` ở index 6, nhưng mình
  viết index 5 (đó là cờ `truncated`). → Sửa chỉ số trong test; *logic bộ tích lũy
  vốn đã đúng*. Sau đó **8 passed.**
- Smoke train full stack (Dueling+Double+PER+N-step): loss 0.0466 hữu hạn, **không NaN**.

**Quyết định:** đi tiếp Task 10.

---

## Task 10 — Ablation runner

**Mục tiêu:** chạy tuần tự cả 6 cấu hình × nhiều seed, đặt tên nhất quán.

**Đã triển khai** ([src/ablation.py](../src/ablation.py)): các cờ `--dry-run`,
`--smoke`, `--seeds`, `--set`. Đặt tên run `phoenix_<tên>_seed<seed>`. Random agent
được ghi thành thư mục *tương thích với compare* (có `summary.json`,
`evaluation.csv`, `config.yaml`, `runtime_metadata.json`; không có checkpoint vì
nó không học).

**Kiểm thử:** `--dry-run` liệt kê 6 experiment. Chạy `--smoke` **cả 6 experiment
đầu-cuối trên GPU** thành công; sau đó `compare` xuất bảng + 6 PNG.

**Quyết định:** đi tiếp Task 11.

---

## Task 11 — Đánh giá / video / demo

**Mục tiêu:** nạp checkpoint, chạy chính sách greedy, ghi video và số liệu.

**Đã triển khai** ([src/evaluate.py](../src/evaluate.py)): tự tìm `config.yaml`
cạnh checkpoint, chạy greedy (không ε), ghi `eval_metrics.json`,
`eval_episodes.csv`, tùy chọn `eval_steps.csv` (action/q_mean/q_max theo từng bước)
và video MP4 mỗi episode.

**Kiểm thử:** đánh giá checkpoint DQN smoke (3 episode): mean 66.7, best 80,
mean_q 0.527, ghi 3 video. **Chạy tốt.**

**Quyết định:** đi tiếp Task 12.

---

## Task 12 — Kiểm tra tổng thể + báo cáo

**Static checks:**
- `compileall` OK; kiểm tra import OK.
- `ruff check --select F,E9` → phát hiện **6 import thừa**, đã tự sửa (`--fix`), giờ sạch.
- Rà soát: **không hardcode số action** (chỉ có `kernel_size=8` của CNN là hợp lệ);
  số action đọc từ `env.action_space.n`.

**Bộ test đầy đủ:** `pytest -q` → **48 passed** (env 7, network 7, replay 4,
schedules 4, dqn_targets 6, checkpoint 4, per 8, nstep 8).

**Kiểm tra chất lượng:** không NaN/Inf, không sai shape, không double frameskip,
target không nhận gradient, dueling trừ mean đúng chiều, target Double đúng, có áp
trọng số PER, N-step có flush, seed truyền xuyên suốt, mọi experiment dùng chung
tiền xử lý.

---

## Bảng kết quả smoke (chỉ xác nhận vận hành — KHÔNG phải hiệu năng)

Chạy ngắn 3.000 environment steps/thuật toán, seed 42, trên RTX 3070 Ti. **Số liệu
chính thức + có khoảng tin cậy** nằm ở báo cáo [BAO_CAO_TRIEN_KHAI_PHOENIX_VI.md](BAO_CAO_TRIEN_KHAI_PHOENIX_VI.md)
§7 (sinh trực tiếp từ `src.compare` và `src.eval_table` trên `outputs/phoenix/`).
Để **tránh trùng lặp và lệch số liệu**, tài liệu này **không lặp lại bảng số** ở đây —
xem bảng chẩn đoán train (§7.1a) và bảng eval 30 episode có CI 95% (§7.2) trong báo cáo.

**Cách đọc bảng này cho đúng:** đừng vội kết luận thuật toán nào tốt hơn. Ở đây
random còn "thắng" các agent vì sau ~2.500 lần cập nhật (với ε còn cao) DQN gần như
chưa học được gì, trong khi chơi ngẫu nhiên ở Phoenix vẫn ăn điểm dễ. Đây là bức
tranh *bình thường của smoke test* và chính là lý do phải chạy full + nhiều seed.
Biểu đồ nằm ở [outputs/phoenix/comparison/](../outputs/phoenix/comparison/).

---

## Tổng kết lỗi đã gặp & cách xử lý

| # | Lỗi | Nguyên nhân | Cách xử lý |
| --- | --- | --- | --- |
| 1 | `DependencyNotInstalled: MoviePy` | gymnasium cần moviepy để ghi video | `pip install moviepy` (thêm vào requirements) |
| 2 | Gradient nhánh advantage = 0 trong test | `Σ_a(A−mean A)=0` — đúng toán, không phải bug | Sửa test dùng loss bất đối xứng |
| 3 | ε ở đầu mút bị lệch float (`0.0100…009`) | sai số dấu phẩy động | Short-circuit trả đúng giá trị đầu/cuối |
| 4 | 2 test N-step fail | dùng nhầm chỉ số tuple (`steps` là index 6) | Sửa chỉ số trong test; logic vốn đúng |
| 5 | `np.trapz` deprecate (numpy 2) | đổi tên API | Dùng `np.trapezoid` khi có |
| 6 | Thiếu `tabulate` | `to_markdown` cần tabulate | `pip install tabulate` |
| — | (Đã phòng ngừa) double frameskip | v5 skip 4 + wrapper skip 4 → 16 | Ép env gốc `frameskip=1` + assert kiểm tra |

---

## Cách chạy huấn luyện đầy đủ

```bash
# Kích hoạt venv rồi chạy 1 thuật toán:
python -m src.train --config configs/phoenix/dqn.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn_per_nstep.yaml

# Chạy cả 6 nấc thang, nhiều seed:
python -m src.ablation --seeds 42 123 2026 --output-dir outputs/phoenix

# Đánh giá + ghi video từ checkpoint:
python -m src.evaluate \
  --checkpoint outputs/phoenix/phoenix_dueling_double_dqn_per_seed42/checkpoints/final.pt \
  --episodes 10 --record-video --per-step-csv

# So sánh + vẽ biểu đồ:
python -m src.compare --runs outputs/phoenix

# Chạy test:
python -m pytest -q
```

**Lưu ý phần cứng (RTX 3070 Ti, 8 GB):**
- Mặc định `replay_capacity=100000` ≈ **5,6 GB RAM**; nếu RAM ≤ 16 GB nên giảm bớt.
- Mặc định `total_timesteps=10.000.000` **environment steps** (≈ 40M ALE frames sau
  `frame_skip=4`) ở ~450 FPS ≈ **~6 giờ/seed**. Khuyên chạy thử 1 run `dqn` trước để
  đo thời gian thực tế rồi mới chạy cả ablation 3 seed.

---

## Hạn chế còn tồn tại

- **Mới chỉ smoke test** (3.000 bước) → chưa hội tụ; số liệu chỉ để kiểm chứng đúng.
- **Mới 1 seed** trong ablation smoke (đã hỗ trợ nhiều seed, chưa chạy).
- **Chưa tinh chỉnh siêu tham số**; đang dùng giá trị chuẩn của Atari-DQN.
- **Chưa kiểm định ý nghĩa thống kê** (cần nhiều seed chạy full).
- **Video** hiện từ checkpoint smoke (agent chơi còn yếu) — đã ghi rõ.
- **Checkpoint chỉ phục vụ đánh giá / tái sử dụng trọng số.** Vòng train **chưa hỗ
  trợ resume**: `agent.load()` khôi phục online/target/optimizer/learn_step, nhưng
  không khôi phục replay buffer, RNG, hàng đợi N-step hay `global_step`. Resume đúng
  nghĩa là hạng mục tương lai.
