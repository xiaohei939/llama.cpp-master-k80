# serve-7b.ps1 - Qwen2.5-Coder-7B-Q4_0 专用启动器
#
# 切分模式（-SplitMode）：
#   none   = 默认。全部层放一张卡（-mg 指定）。7B-Q4_0 只有 4.1 GB，单卡装得下，
#            没有跨卡同步开销，单条请求最快。
#   layer  = 两张卡各拿一半层（流水线），两块卡都参与，显存各占一半；
#            单条请求不会更快，总读取字节数不变还多一次 PCIe 往返。
#   row    = 每个矩阵按行切开，两张卡并行算同一个算子；代价是每次 matmul 后要跨卡 reduce。
#
# 例：两张卡都跑 → serve-7b.cmd -SplitMode layer -TensorSplit 1,1
#
# 端口用 8081，和 27B 的 serve-k80.cmd（8080）区分开。

[CmdletBinding()]
param(
    [string]$Model      = 'D:\Models\Qwen2.5-7B\qwen2.5-coder-7b-instruct-q4_0.gguf',
    [string]$BinDir     = 'D:\llama.cpp-master\build-k80\bin',
    [int]   $Ctx        = 32768,
    [string]$KvTypeK    = 'f16',      # 必须 f16：q4_0 的 K cache 会让这个 7B 模型输出乱码（实测）
    [string]$KvTypeV    = 'f16',
    [int]   $Parallel   = 1,
    [int]   $Batch      = 2048,
    [int]   $Ubatch     = 512,
    [int]   $Threads    = 16,
    [int]   $Ngl        = 999,
    [string]$SplitMode  = 'none',     # none | layer | row
    [string]$TensorSplit= '1,0',
    [int]   $MainGpu    = 0,
    [string]$HostAddr   = '127.0.0.1',
    [int]   $Port       = 8081,
    [string]$Alias      = 'qwen25-coder-7b'
)

$ErrorActionPreference = 'Stop'

$exe = Join-Path $BinDir 'llama-server.exe'
if (-not (Test-Path $exe))   { throw "not built yet: $exe" }
if (-not (Test-Path $Model)) { throw "model not found: $Model" }

$cudaBin = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin'
$env:PATH = "$cudaBin;$BinDir;" + $env:PATH

$cliArgs = @(
    '-m', $Model,
    '--alias', $Alias,
    '-c',  "$Ctx",
    '-np', "$Parallel",
    '-ctk', $KvTypeK,
    '-ctv', $KvTypeV,
    '-b',  "$Batch",
    '-ub', "$Ubatch",
    '-t',  "$Threads",
    '-ngl', "$Ngl",
    '-sm', $SplitMode,
    '-mg', "$MainGpu",
    '-ts', $TensorSplit,
    '-fa', 'off',                    # sm_37 没有 FlashAttention 内核
    '--jinja',
    '--reasoning', 'off',
    '--no-reasoning-preserve',
    '--host', $HostAddr,
    '--port', "$Port"
)

Write-Host '== llama-server: Qwen2.5-Coder-7B-Q4_0 on one Tesla K80 ==' -ForegroundColor Cyan
Write-Host ("   {0}" -f ($cliArgs -join ' '))
Write-Host ''
Write-Host ("   API     : http://{0}:{1}/v1/chat/completions" -f $HostAddr, $Port)
Write-Host ("   models  : http://{0}:{1}/v1/models" -f $HostAddr, $Port)
Write-Host ("   health  : http://{0}:{1}/health" -f $HostAddr, $Port)
Write-Host '   Ctrl+C 停止（不要关窗口）'
Write-Host ''

& $exe @cliArgs
