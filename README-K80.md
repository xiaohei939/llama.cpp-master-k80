# Tesla K80 (Kepler / sm_37) 支持 + 双卡分层推理

本目录的 llama.cpp 已被改造为可以在 **Tesla K80（compute capability 3.7, sm_37）** 上编译并运行，
并且两块 K80 可以通过 **layer split（分层）** 同时参与推理。

- 编译产物：`build-k80\bin\*.exe`（Ninja 单配置构建，无 Release 子目录）
- 一键构建：`build-k80.ps1`
- 一键运行：`run-k80.ps1`

---

## 1. 为什么 K80 需要改代码

CUDA 后端默认假设设备至少是 Pascal（sm_60）以上，K80 存在四类硬性缺失：

| 能力 | 最低架构 | K80 (sm_37) | 后果 |
|---|---|---|---|
| `__dp4a` 字节点积 | sm_61 | 无 | MMQ 快速路径不可用，走模拟实现 |
| 快速 fp16 / half2 运算 | sm_53 | 无 | `FP16_AVAILABLE` 关闭，走 fp32 转换路径 |
| cuBLAS **Ex / Lt** 内核 | — | **无内核** | `cublasGemmEx()` 直接返回 `CUBLAS_STATUS_ARCH_MISMATCH` |
| >48 KiB 动态共享内存 opt-in | sm_70 | 无 | `cudaFuncSetAttribute` 报错 |
| cp.async / VMM / CUDA Graph | sm_80 / sm_60 | 无 | 相关内核整体关闭 |

此外 **CUDA 12 起已删除 sm_35/sm_37**，所以只能用 **CUDA 11.8**（本机已安装）。K80 目前的
驱动 472.12 属于 CUDA 11.x 家族，依靠 minor version compatibility 可直接运行 11.8 编译的二进制，
**不需要升级驱动**。

## 2. 源码改动清单

| # | 文件 | 改动 |
|---|---|---|
| 1 | `ggml/CMakeLists.txt` | 新增开关 `GGML_CUDA_LEGACY_KEPLER` |
| 2 | `ggml/src/ggml-cuda/CMakeLists.txt` | Kepler 档案：强制 `CMAKE_CUDA_ARCHITECTURES=37`、关闭 FA / NCCL / CUDA Graph / VMM、精简 FA 实例、拒绝 CUDA ≥ 12；追加 `-allow-unsupported-compiler` |
| 3 | `ggml/src/ggml-cuda/common.cuh` | ① `CUDA_SET_SHARED_MEMORY_LIMIT` 在 cc < 7.0 时跳过 `cudaFuncSetAttribute`；② 新增 `GGML_CUDA_CUBLAS_GEMM_ALGO(cc)`（Volta 以下不用 `*_TENSOR_OP` 算法）；③ cuBLAS math mode 仅在 Ampere+ 打开 TF32 |
| 4 | `ggml/src/ggml-cuda/ggml-cuda.cu` | ① `<nvml.h>` 改为 `__has_include` 可选（CUDA 11.8 不自带该头文件），NVML 代码块整体条件编译并提供 `should_use_fp32_acc` 兜底；② **新增 Kepler 专用 legacy cuBLAS 路径**：cc < 6.0 时用 `cublasSgemm` / `cublasSgemmStridedBatched` / `cublasSgemmBatched` 取代所有 `*Ex` 调用；③ 3 处 GEMM 算法改用上面的宏 |
| 5 | `ggml/src/ggml-cuda/conv2d.cu`、`conv3d.cu` | GEMM 算法同样改用 `GGML_CUDA_CUBLAS_GEMM_ALGO()` |

内核代码本身不需要改：这个版本的 CUDA 内核已经用 `FP16_AVAILABLE` / `FAST_FP16_AVAILABLE` /
`CP_ASYNC_AVAILABLE` / `TURING_MMA_AVAILABLE` 等宏做了 pre-Pascal 分支，只是编译系统从未允许
把 `CMAKE_CUDA_ARCHITECTURES` 设成 37。

## 3. 构建

```powershell
cd D:\llama.cpp-master
.\build-k80.cmd                  # 推荐：批处理包装，自动绕过 PowerShell 执行策略
.\build-k80.cmd -Reconfigure     # 全量重配 + 重建
```

如果 PowerShell 允许运行脚本，也可以直接 `.\build-k80.ps1`。
（本机默认执行策略禁止运行 .ps1，所以提供了 `.cmd` 包装：内部用
`powershell -ExecutionPolicy Bypass -File` 调用。）

脚本做的事：

1. 导入 `D:\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat` 的环境；
2. 设置 `CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8`；
3. 设置 `NVCC_PREPEND_FLAGS=-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`
   （MSVC 19.44 的 STL 断言 CUDA ≥ 12.4，必须打这个补丁才能用 11.8 编译）；
4. `cmake -G Ninja -DGGML_CUDA=ON -DGGML_CUDA_LEGACY_KEPLER=ON ...`。

配置阶段会打印：

```
-- ggml-cuda: Kepler profile, targeting sm_37 (Tesla K80)
-- Using CMAKE_CUDA_ARCHITECTURES=37
```

## 4. 运行（双卡分层）

```powershell
cd D:\llama.cpp-master
.\run-k80.cmd                                   # 默认 27B IQ2_S 模型
.\run-k80.cmd -Model D:\Models\xxx.gguf -Ctx 8192
.\run-k80.cmd -Bench                            # llama-bench 性能测试
```

等价的手工命令：

```powershell
build-k80\bin\llama-cli.exe -m D:\Models\Qwen3.827B\Qwen3.8-27B-UD-IQ2_S.gguf `
    -ngl 999 -sm layer -ts 1,1 -fa off -c 4096 -st -p "你好"
```

关键参数：

- `-sm layer`：**分层切分**，每块卡各持有连续的若干层 + 对应 KV cache，只有隐状态过 PCIe。
  这是 K80 唯一推荐的模式（无 NVLink、无张量核，row/tensor 切分每次 matmul 都要同步，非常慢）。
- `-ts 1,1`：两块卡平均分配（默认按显存比例，也是 1:1）。
- `-fa off`：关闭 FlashAttention（sm_37 无对应内核）。
- `-ngl 999`：全部层下卡。

### 验证分层确实生效

日志里会出现：

```
system_info: CUDA : ARCHS = 370 | NO_VMM
load_tensors: layer   0 assigned to device CUDA0
...
load_tensors: layer  33 assigned to device CUDA1
load_tensors:        CUDA0 model buffer size =  3143.98 MiB
load_tensors:        CUDA1 model buffer size =  4480.22 MiB
```

`llama-cli --list-devices` 输出：

```
Available devices:
  CUDA0: Tesla K80 (11520 MiB, 10594 MiB free)
  CUDA1: Tesla K80 (11520 MiB, 10594 MiB free)
```

## 5. 实测结果（本机，2 × Tesla K80，Qwen3.8-27B-UD-IQ2_S，64 层，2048 ctx）

```
load_tensors: layer 0..32  -> CUDA0
load_tensors: layer 33..64 -> CUDA1
CUDA0 model buffer 3143.98 MiB | CUDA1 model buffer 4480.22 MiB
prompt eval:  5.54 t/s  (180.63 ms/token)
generation :  3.72 t/s  (268.51 ms/token)
```

`llama-bench -p 256 -n 32`：

| test | t/s |
|---|---|
| pp256 | 29.78 ± 0.00 |
| tg32  | 3.58 ± 0.00 |

显存占用（运行中）：CUDA0 3599 MiB / CUDA1 4839 MiB（均含 KV cache 与 compute buffer）。

## 6. 已知限制

- **只能用 CUDA ≤ 11.8**，CUDA 12 已移除 sm_35/sm_37。
- **无 FlashAttention**：长上下文走通用 attention 路径，显存和速度都不如 Ampere+。
- **无 MMQ**：prefill（batch > 1）走"反量化 → f32 SGEMM"，生成阶段（batch = 1）走 MMVQ 自研内核。
- **cuBLAS 的 Ex / Lt API 在 Kepler 上完全没有内核**，因此所有 GEMM 都退化为 f32 legacy SGEMM。
  K80 的 fp16 本身就是 1/64 速率，退到 fp32 的损失很小。
- 无 CUDA Graph、无 NCCL、无 VMM（全部关闭），多卡通信走普通 cudaMemcpy。
- 视觉/多模态分支（conv2d/conv3d 的 cuBLAS 路径）在 Kepler 上自动禁用 BLAS，走自研卷积核。

## 7. 常驻 API 服务（用这个，不要用 llama-cli）

```bat
cd D:\llama.cpp-master
serve-k80.cmd                              :: 默认：32K 上下文 + 视觉 + MTP
serve-k80.cmd -Ctx 16384 -Port 8081        :: 改上下文/端口
serve-k80.cmd -Reasoning on                :: 打开思考链（更慢）
serve-k80.cmd -NoMtp -NoVision             :: 关掉 MTP / 视觉
serve-k80.cmd -MmprojOffload               :: 视觉投影器放 GPU（吃 0.9 GiB 显存）
```

**为什么之前会"自己问一个问题然后退出"**：`run-k80.cmd` 调用的是 `llama-cli`，它是
一次性问答程序，会自动把 `-p` 的内容问一遍然后退出。要 API 必须用 `llama-server`，
即 `serve-k80.cmd`，它常驻监听，不提问、不退出。

接口（OpenAI 兼容）：

| 用途 | 地址 |
|---|---|
| 对话 | `POST http://127.0.0.1:8080/v1/chat/completions` |
| 模型列表 | `GET http://127.0.0.1:8080/v1/models` |
| 健康检查 | `GET http://127.0.0.1:8080/health` |
| 补全（非对话） | `POST http://127.0.0.1:8080/v1/completions` |

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"你好"}],"max_tokens":128}'
```

> 这个构建没有嵌入 WebUI 静态资源（编译时从 HF 拉 UI 资产失败），所以浏览器打开
> `http://127.0.0.1:8080/` 会返回 404 —— 这是预期的，接口全在 `/v1/*` 下面。

## 8. 性能调优实测（27B IQ2_S，2×K80，API 实测）

> ⚠️ 本节是 IQ2_S 时代的旧数据，只作历史记录。**当前定版是 Q4_0 + 32K + MTP，
> 见 §11**（同样的 API 口径，4.63 → 6.33 t/s）。

| 配置 | 生成 t/s | 备注 |
|---|---|---|
| 默认（无 MTP，ub 512） | 3.74 | 基线 |
| MTP `--spec-draft-n-max 3` | 2.90 | 命中率仅 26%，草稿白算，**更慢** |
| MTP `--spec-draft-n-max 1` | **4.88** | 命中 37/50 = 74%，IQ2_S 时代的默认 |

最终默认参数与理由：

```
-c 32768 -np 1                 # 32K 上下文，单 slot 把全部 KV 给一个请求
-ctk q4_0 -ctv f16             # K 侧 4bit；V 侧量化需要 FlashAttention，sm_37 没有
-ub 512 -b 2048                # prefill 分批，越大越快（显存换速度）
-md mtp-*.gguf --spec-type draft-mtp --spec-draft-n-max 1
--mmproj mmproj-F16.gguf --mmproj-device none    # 视觉可用，投影器放 CPU 省 0.9 GiB
-fa off                        # sm_37 无 FA 内核
--reasoning off                # 关思考链，否则 3~5 倍等待
-ts 1,1 -sm layer              # 双卡分层
```

显存实测（32K + MTP）：CUDA0 8889 MiB / CUDA1 7297 MiB。

## 9. 关于"128K 上下文"和"4bit 精度"

**128K 上下文做不到，是显存物理限制**：27B 这档模型 f16 KV ≈ 256 KiB/token，
128K token 需要约 32 GiB，两张 K80 加起来只有 23 GiB（且 WDDM 桌面还要占约 1 GiB）。
把 K 压到 q4 后约 6 GiB/32K，实测 32K + MTP 已到 8.9/7.3 GiB；64K 直接分配失败。
想再大只能减层、换更小的模型，或用 `-Ctx` 自己试探（`-Ctx 40960` 是下一步可试的值）。

**"精度改成 4bit"要分清是哪一层**：

| 对象 | 现状 | 怎么做 |
|---|---|---|
| 权重 | IQ2_S（2.5 bpw） | 不能就地转 4bit：`llama-quantize` 只能从 F16/BF16 往下压，IQ2_S 没有可恢复的精度。需要另下一个 **Q4_0 / Q4_K_M** 的 GGUF（约 16 GiB，装得下但 KV 空间会被挤掉一半） |
| KV cache | K 已 q4_0，V 必须 f16 | V 量化要求 FlashAttention，sm_37 没有该内核，`-ctv q4_0` 会直接报 `quantized V cache requires flash_attn` |
| 计算 | f32（cuBLAS legacy SGEMM） | K80 的 fp16 是 1/64 速率，且 cuBLAS Ex 在 Kepler 无内核，f32 是唯一可用且不亏的选择 |

**再快一点的唯一途径**：换 Q4_0 权重。IQ2_S 的码本解码在没有 `__dp4a` 的 Kepler 上极贵
（实测有效算力只有 ~100 GFLOP/s，约峰值的 1%），这是 3.7→4.9 t/s 的天花板原因。

## 10. 第二个启动器：Qwen2.5-Coder-7B（单卡，最快）

```bat
serve-7b.cmd                       :: 默认 32K 上下文、单卡、端口 8081
serve-7b.cmd -MainGpu 1            :: 换到第二张卡
serve-7b.cmd -Port 8082            :: 换端口
```

**为什么单卡**：7B-Q4_0 只有 4.13 GB，一张 K80 装得下全部 28 层。双卡 layer split 是流水线，
总读取字节不变却多一次 PCIe 往返 + 同步 → 只会更慢。所以固定 `-sm none -mg 0`。

实测（Q4_0，32K，单卡 K80）：

| 指标 | 数值 |
|---|---|
| prompt 处理 | 24.2 t/s |
| 生成 | **13.3 t/s** |
| 显存 | 8062 MiB / 11520 MiB |

对比同一张卡上的 27B（Q4_0，双卡分层）：生成 4.5~5.1 t/s、prompt 5.8 t/s。
**7B 比 27B 快约 2.7 倍**，因为每 token 要读的权重只有 1/3.6。

⚠️ **踩过的坑**：7B 用 `-ctk q4_0`（4bit K cache）时输出会变成乱码
（`使用 reprint 函数`、`稨序` 这种），换回 `-ctk f16` 立刻恢复正常，速度只掉 13.4→13.3 t/s。
所以 `serve-7b.ps1` 的默认值是 **f16 KV**。27B 那边用 q4_0 K 没发现问题，但显存不够时
它是第一个该关的优化项。

**两个服务不能同时开**：27B 要吃掉两张卡共 18.5 GB，7B 单卡要 8 GB，加起来超过 23 GB。
先停一个再起另一个（`Ctrl+C`）。

## 11. 定版：27B-Q4_0 + 32K 上下文（2026-12-11 实测，当前默认）

目标：**单一编码流、最少 32K 上下文、解码速度最大化**。结论先给：

| 指标 | 数值 |
|---|---|
| 解码（generation） | **6.33 t/s**（不开投机 4.63 t/s） |
| 预填（prompt processing） | 28 t/s → 620 token 代码提示 **22.1 s** 出第一个字 |
| 重复同一提示（prompt cache 命中） | TTFT 降到 **0.65 s** |
| 显存 | CUDA0 10966 MiB / CUDA1 10895 MiB（单卡 11520） |
| 上下文 | 32768 |
| 输出质量 | 无损：MTP 投机解码是精确校验，不改变分布 |

### 定版参数

```bat
serve-k80.cmd
```

等价手写命令：

```powershell
build-k80\bin\llama-server.exe `
  -m D:\Models\Qwen3.827B\Qwen3.8-27B-Q4_0.gguf `
  -c 32768 -np 1 -t 16 -ub 256 -b 2048 `
  -ngl 999 -sm layer -ts 0.9,1.1 -fa off -ctk q4_0 -ctv f16 `
  --jinja -rea off --reasoning-budget 0 --no-reasoning-preserve `
  --spec-type draft-mtp --spec-draft-model D:\Models\Qwen3.827B\mtp-Qwen3.8-27B-Q4_0.gguf `
  --spec-draft-n-max 1 --spec-draft-n-ubatch 64 --spec-draft-device CUDA0 `
  --mmproj D:\Models\Qwen3.827B\mmproj-F16.gguf --mmproj-device none `
  --host 127.0.0.1 --port 8080
```

每个参数的**因果**（改之前先读）：

| 参数 | 为什么是这个值 |
|---|---|
| `-ts 0.9,1.1` | 不对称分层：草稿模型要占 CUDA0 约 1.3 GiB，1:1 分层在 32K 下启动就 OOM。给 CUDA0 少分几层正好腾出这笔显存 |
| `-ub 256` | 物理批。加载草稿模型后 512 需要 1.67 GiB 计算缓冲，CUDA1 装不下（OOM）；256 保住了 28 t/s 的预填 |
| `-np 1` | **关键**。不写默认开 4 个 slot，上下文和 KV/草稿缓存全按 4 份分配，32K 下必 OOM |
| `-ctk q4_0` / `-ctv f16` | Qwen3.5 是混合架构（`full_attention_interval=4`），只有 1/4 层有全注意力，32K 的 KV 一共才 ~1 GiB/卡；K 再压一半给草稿腾地方。V 量化要 FlashAttention，sm_37 没有 |
| `-fa off` | Kepler 无 FA 内核 |
| `--spec-draft-n-max 1` | MTP 头的单 token 接受率约 58% → 1.35x。n-max 2/3 实测**没有任何提升**，边际接受率接近 0 |
| `-rea off` + `--reasoning-budget 0` | 否则先吐思考链：6 t/s 下 1000 token 的思考等于 3 分钟白屏 |
| `--mmproj-device none` | 视觉投影器留在 CPU（占 0.9 GiB 内存不占显存），纯文本请求完全不碰它 |

### 实测矩阵（32K、Q4_0、`build-k80\bench\results.csv`）

| 配置 | 解码 t/s | 说明 |
|---|---|---|
| `-sm layer -ts 1,1 -ub 256`，无投机 | 4.79 | 基线 |
| 同上 + `--spec-type ngram-simple` | 4.70 | 短提示没有可复制的 n-gram，无收益 |
| `-ub 128` / `-ub 64`，无投机 | 4.70 / 4.63 | 解码与 ub 无关，只影响预填 |
| `-ts 0.9,1.1 -ub 256` + **MTP n1** | **6.33** | 定版 |
| 同上 `-ub 128` + MTP n1 / n2 | 6.34 / 6.28 | n-max 2 无增益 |
| 同上 `-ub 512` + MTP n1 | — | **OOM**：预填计算缓冲要 1.67 GiB，CUDA1 无空间 |
| `-sm row`（双卡并行算一个 token） | — | **不可用**：`device CUDA0 does not support split buffers`。这个 CUDA 后端根本没实现 split buffer |
| ngram 系列 ×4、`-ts 1.1,0.9` 变体 | — | **全部 OOM**：投机验证需要按上下文大小的回滚缓冲，32K 下装不进去 |

### 为什么 15 t/s 在这台机器上做不到（算一遍就清楚）

1. 生成 1 个 token 必须把**全部权重**从显存读一遍：Q4_0 = **14.95 GB**。
2. 分层切分下两张卡是**流水线串行**：GPU0 算完自己那份，GPU1 才开始。所以一个 token 的
   时间 = 7.5 GB / 240 GB/s + 7.5 GB / 240 GB/s = 62.3 ms。
   （K80 每颗 GPU 的 GDDR5 带宽是 240 GB/s，整卡 480 GB/s；`-sm row` 不可用，双卡带宽
   无法同时服务同一个 token。）
3. 于是**物理天花板 = 1000 / 62.3 = 16.0 t/s**，这是 100% 打满显存带宽的理想值。
4. 实测 4.63 t/s ≈ 216 ms/token ≈ **70 GB/s ≈ 峰值的 29%**——这就是 Kepler 上
   `mul_mat_vec_q`（无 `__dp4a`，4 次乘法模拟一次字节点积）的真实效率。
5. 要 15 t/s 就是 224 GB/s = **峰值的 93%**。batch=1 的量化矩阵-向量乘在任何 GPU 上都
   到不了这个数（连 3090 上也就 60% 左右）。

**唯一能绕开这道墙的手段是"一次权重量读、产出多个 token"**，也就是投机解码。它的收益
上限由接受率决定：MTP 头只给到 1.35x（1.58 token/批）。要做到 15 t/s 需要每批稳定产出
≥3.2 个接受 token，这需要更强的草稿器（EAGLE3/dFlash 之类，本机没有对应权重），或者
换一张有张量核的卡。

### 其他辅助脚本

| 脚本 | 用途 |
|---|---|
| `serve-k80.ps1` / `.cmd` | 常驻服务（本节定版参数，含 `-NoSpec -NoVision -Ctx -Ubatch -DryRun` 开关） |
| `test-k80.ps1` | 客户端诊断：量 TTFT、解码 t/s、prompt cache 是否生效。**"发你好十分钟没反应"先跑这个** |
| `bench-config.ps1` | 真机基准台：起 server → 发请求 → 记显存 → 杀掉，结果写 `build-k80\bench\results.csv` |

```bat
serve-k80.cmd -DryRun                          :: 只打印将要执行的命令
powershell -ExecutionPolicy Bypass -File test-k80.ps1 -PromptFile build-k80\prompt-code.txt
powershell -ExecutionPolicy Bypass -File bench-config.ps1 -Name mytest -ArgLine "-sm layer -ts 1,1 -ub 256 -fa off -ctk q4_0 -ctv f16"
```

### 还能做、但没做的（按收益排序）

1. **换一张有张量核的卡**（3090/4090/5090）：同样 27B-Q4_0 直接 40+ t/s。这是唯一能
   真正拿到 15~30 t/s 的路。
2. **`--prune-layers` 砍层**：`llama-quantize --prune-layers 7,15,23,...` 每砍 8/64 层，
   读的权重少 12.5%，解码约 +12%，但代码能力会明显下降（不止 30%）。
3. **收窄提示**：预填 28 t/s，贴 3000 token 的代码要等 107 s。能不贴整份文件就不贴，
   或者先用 `prompt cache` 让同一前缀只算一次（实测第二次 TTFT 0.65 s）。
4. **改 Kepler 的 MMVQ 内核参数**（`calc_nwarps` / `calc_rows_per_block` 对 sm_37 单独
   调），理论上有 1.3~1.5x，但要重建并逐配置实测，失败会拖慢，风险大于收益。


