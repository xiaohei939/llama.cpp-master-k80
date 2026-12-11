经过对llama的重新编译，已经使他能够支持Tesla K80 计算卡的cuda11显卡运行。
已测试Qwen3.8 27B模型，解码速度在3tok/s。
经过最大化的优化+MTP设置 解码速度提到5tok/s


最优测试  需要二次对llama 重新编译 让他模仿Strata的加速机制
即利用内存+硬盘的能力加速模型 不会二次编译可以让ai来替你做。

使用Qwen3.5 35B MOE模型 使用此机制可以加速到15tok/s
即Qwen3.5-35B-A3B-MXFP4_MOE_F16.gguf

可在windows上运行。

                                                                                 创杰AI测试 https://agi.baimingnet.cn/
