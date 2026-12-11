# serve-k80.ps1 - llama-server for 2x Tesla K80 (Kepler sm_37), tuned for a single
#                 interactive coding stream: 32K context, Q4_0 27B, MTP speculative decoding.
#
# Measured on this machine (see README-K80.md for the full matrix):
#   decode 6.33 tok/s   (4.63 tok/s without speculation)
#   prefill 28 tok/s    (620 token code prompt -> 22 s time-to-first-token)
#   VRAM 10966 / 10895 MiB of 11520 per card
#
# Why every flag is what it is - read this before changing anything:
#
#   -ts 0.9,1.1   Layer split with the *second* card carrying more layers, because the
#                 MTP draft model lives on CUDA0. The draft needs ~1.3 GiB and the
#                 equal 1,1 split leaves no room for it at 32K context (startup OOM).
#                 Giving CUDA0 fewer layers buys exactly that headroom.
#   -ub 256       The physical batch. 512 does not fit once the draft model is loaded
#                 (compute buffer needs 1.67 GiB on CUDA1 -> OOM). 256 keeps prefill at
#                 ~28 tok/s. Lower it only if you also lower -c.
#   -ctk q4_0     KV for the K side only. Qwen3.5 is a hybrid model: only every 4th layer
#                 has full attention, so 32K costs just ~1 GiB per card even at f16.
#                 q4_0 halves the K side again and leaves room for the draft model.
#                 V stays f16: quantized V needs FlashAttention, which sm_37 does not have.
#   -fa off       Kepler has no FA kernels in this build.
#   draft-mtp 1   The MTP head accepts ~58% of one drafted token -> 1.35x throughput.
#                 n-max 2 and 3 were measured: no further gain, marginal accepts are ~0.
#   -rea off + --reasoning-budget 0
#                 Without these the model streams thinking tokens first: at 6 tok/s a
#                 1000-token thought block is a 3 minute blank screen.
#   -np 1         One slot. The default of 4 splits the context and multiplies the KV
#                 and draft allocations - that alone OOMs at 32K.
#
# Usage (from a cmd prompt, execution policy blocks .ps1 here):
#   serve-k80.cmd                          default: 32K + MTP + vision
#   serve-k80.cmd -NoSpec                  no speculative decoding (4.63 tok/s, 1.3 GiB free)
#   serve-k80.cmd -Ctx 16384               smaller context
#   serve-k80.cmd -NoVision                skip the multimodal projector (saves ~0.9 GiB RAM)
#   serve-k80.cmd -Port 8081 -HostAddr 0.0.0.0
#
# ASCII-only on purpose: this file is launched through powershell -File, and a BOM-less
# UTF-8 file with non-ASCII text is mis-decoded by PowerShell 5.1.

[CmdletBinding()]
param(
    [string] $Model     = 'D:\Models\Qwen3.827B\Qwen3.8-27B-Q4_0.gguf',
    [string] $Mmproj    = 'D:\Models\Qwen3.827B\mmproj-F16.gguf',
    [string] $Draft     = 'D:\Models\Qwen3.827B\mtp-Qwen3.8-27B-Q4_0.gguf',
    [string] $BinDir    = 'D:\llama.cpp-master\build-k80\bin',
    [int]    $Ctx       = 32768,
    [int]    $Ubatch    = 256,
    [int]    $Batch     = 2048,
    [string] $KvTypeK   = 'q4_0',
    [string] $KvTypeV   = 'f16',
    [int]    $Parallel  = 1,
    [int]    $Ngl       = 999,
    [int]    $Threads   = 16,
    [string] $SplitMode = 'layer',
    [string] $TensorSplit = '0.9,1.1',
    [int]    $DraftMax  = 1,
    [string] $DraftDev  = 'CUDA0',
    [string] $Reasoning = 'off',
    [int]    $ReasoningBudget = 0,
    [string] $HostAddr  = '127.0.0.1',
    [int]    $Port      = 8080,
    [string] $Alias     = 'qwen38-27b-q4-k80',
    [switch] $NoSpec,
    [switch] $NoVision,
    [switch] $DryRun
)

$ErrorActionPreference = 'Stop'

$exe = Join-Path $BinDir 'llama-server.exe'
if (-not (Test-Path $exe))   { throw "not built yet: $exe" }
if (-not (Test-Path $Model)) { throw "model not found: $Model" }

# the CUDA runtime lives in the toolkit, not next to the exe
$cudaBin = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin'
$env:PATH = "$cudaBin;$BinDir;" + $env:PATH

if ($DryRun) {
    Write-Host '== would run ==' -ForegroundColor Cyan
    Write-Host ("   {0} -m {1} -c {2} -np {3} -ub {4} -b {5} -t {6} -sm {7} -ts {8} -ngl {9} -fa off -ctk {10} -ctv {11} -rea {12} --reasoning-budget {13}" -f `
        $exe, $Model, $Ctx, $Parallel, $Ubatch, $Batch, $Threads, $SplitMode, $TensorSplit, $Ngl, $KvTypeK, $KvTypeV, $Reasoning, $ReasoningBudget)
    Write-Host ("   spec: {0}" -f $(if ($NoSpec) { 'off' } else { "draft-mtp n-max $DraftMax on $DraftDev ($Draft)" }))
    Write-Host ("   vision: {0}" -f $(if ($NoVision) { 'off' } else { "$Mmproj on CPU" }))
    return
}

$cliArgs = @(
    '-m', $Model,
    '--alias', $Alias,
    '-c', "$Ctx",
    '-np', "$Parallel",
    '-ctk', $KvTypeK,
    '-ctv', $KvTypeV,
    '-b', "$Batch",
    '-ub', "$Ubatch",
    '-t', "$Threads",
    '-ngl', "$Ngl",
    '-sm', $SplitMode,
    '-ts', $TensorSplit,
    '-fa', 'off',
    '--jinja',
    '-rea', $Reasoning,
    '--reasoning-budget', "$ReasoningBudget",
    '--no-reasoning-preserve',
    '--host', $HostAddr,
    '--port', "$Port"
)

if (-not $NoVision -and (Test-Path $Mmproj)) {
    # keep the projector on the CPU: it costs 0.9 GiB of system RAM, not VRAM, and text
    # requests never touch it. --mmproj-offload would need VRAM we do not have.
    $cliArgs += @('--mmproj', $Mmproj, '--mmproj-device', 'none')
} elseif (-not $NoVision) {
    Write-Warning "mmproj not found, vision disabled: $Mmproj"
}

if (-not $NoSpec) {
    if (Test-Path $Draft) {
        $cliArgs += @(
            '--spec-type', 'draft-mtp',
            '--spec-draft-model', $Draft,
            '--spec-draft-n-max', "$DraftMax",
            '--spec-draft-n-ubatch', '64',
            '--spec-draft-device', $DraftDev
        )
    } else {
        Write-Warning "MTP draft not found, speculative decoding disabled: $Draft"
    }
}

Write-Host '== llama-server - 2x Tesla K80, Q4_0 27B, 32K ctx ==' -ForegroundColor Cyan
Write-Host ("   {0}" -f ($cliArgs -join ' '))
Write-Host ''
Write-Host ("   API      : http://{0}:{1}/v1/chat/completions" -f $HostAddr, $Port)
Write-Host ("   models   : http://{0}:{1}/v1/models" -f $HostAddr, $Port)
Write-Host ("   health   : http://{0}:{1}/health" -f $HostAddr, $Port)
Write-Host ''
Write-Host '   expected on this box: ~22 s to first token for a 600 token prompt,'
Write-Host '                         then ~6.3 token/s of code.'
Write-Host '   Ctrl+C stops it. Test it with: powershell -ExecutionPolicy Bypass -File test-k80.ps1'
Write-Host ''

& $exe @cliArgs
