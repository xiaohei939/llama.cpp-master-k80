# llama.cpp K80

让 llama.cpp 在 Tesla K80 计算卡（CUDA 11）上跑起来。

经过对 llama 的重新编译，已经使他能够支持 Tesla K80 计算卡的 cuda11 显卡运行。

已测试 Qwen3.8 27B 模型，解码速度在 3 tok/s。
经过最大化的优化 + MTP 设置，解码速度提到 5 tok/s。

## 最优测试

需要二次对 llama 重新编译，让他模仿 Strata 的加速机制，即利用内存 + 硬盘的能力加速模型；不会二次编译可以让 AI 来替你做。

使用 Qwen3.5 35B MOE 模型，使用此机制可以加速到 15 tok/s，
即 `Qwen3.5-35B-A3B-MXFP4_MOE_F16.gguf`。

可在 Windows 上运行。

## 项目地址

llama-K80 项目开源地址：

<https://github.com/xiaohei939/llama.cpp-master-k80>

---

上游 llama.cpp 原始文档见 [README-LLAMA-CPP.md](README-LLAMA-CPP.md)，编译与 K80 适配细节见 [README-K80.md](README-K80.md)。

创杰AI测试 <https://agi.baimingnet.cn/>
