# bench-config.ps1 - launch llama-server with one config, measure it over HTTP, kill it.
#
# This is the only honest way to compare settings: llama-bench does not do layer
# split for a 15 GB model, and llama-cli/completion in this build are stubs that
# refuse the speculative-decoding flags. The server is the thing you actually run,
# so measure the server.
#
# Usage:
#   .\bench-config.ps1 -Name "A-layer-nospec" -ArgLine "-sm layer -ts 1,1 -ub 512"
#   .\bench-config.ps1 -Name "B-row"          -ArgLine "-sm row   -ts 1,1 -ub 256 -mg 0"
#
# Output: one row in bench\results.csv plus a per-config server log in bench\.
# ASCII-only on purpose.

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string] $Name,
    [string] $ArgLine      = '',
    [string] $Model        = 'D:\Models\Qwen3.827B\Qwen3.8-27B-Q4_0.gguf',
    [string] $BinDir       = 'D:\llama.cpp-master\build-k80\bin',
    [int]    $Port         = 8099,
    [int]    $Ctx          = 32768,
    [int]    $MaxTokens    = 160,
    [int]    $ReadyTimeout = 420,
    [string] $OutDir       = 'D:\llama.cpp-master\build-k80\bench',
    [string] $Prompt       = '',  # default prompt built below
    [string] $PromptFile   = ''   # alternative: read the prompt from a file (long code context)
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not [string]::IsNullOrEmpty($PromptFile)) {
    if (-not (Test-Path $PromptFile)) { throw "missing prompt file $PromptFile" }
    $Prompt = Get-Content $PromptFile -Raw
}
if ([string]::IsNullOrEmpty($Prompt)) {
    $Prompt = 'Write a Python implementation of an LRU cache class using OrderedDict, with get and put methods, full type hints and docstrings. Then explain the time complexity of each operation.'
}

$exe = Join-Path $BinDir 'llama-server.exe'
if (-not (Test-Path $exe)) { throw "missing $exe" }

# CUDA runtime dlls live in the toolkit, not next to the exe
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin;$BinDir;" + $env:PATH

# -rea off + --reasoning-budget 0: without these the model streams everything into
# delta.reasoning_content, so a content-only counter reports "0 chunk/s" while the
# GPU is actually working. Both are also the right settings for a fast chat server.
$baseArgs = @('-m', $Model, '--host', '127.0.0.1', '--port', "$Port", '-c', "$Ctx", '-t', '16',
              '-np', '1', '--no-reasoning-preserve',
              '--jinja', '-rea', 'off', '--reasoning-budget', '0')
$argList  = @()
if (-not [string]::IsNullOrWhiteSpace($ArgLine)) {
    $argList = $ArgLine.Split(' ') | Where-Object { $_ -ne '' }
}

$log = Join-Path $OutDir "$Name.log"
if (Test-Path $log) { Remove-Item $log -Force }
$errLog = Join-Path $OutDir "$Name.err.log"
if (Test-Path $errLog) { Remove-Item $errLog -Force }

# kill anything still holding the port
Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
    Where-Object { $_.LocalPort -eq $Port } |
    ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 400

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$proc = Start-Process -FilePath $exe -ArgumentList ($baseArgs + $argList) -PassThru -NoNewWindow `
    -RedirectStandardOutput $log -RedirectStandardError $errLog
Write-Host ("[{0}] pid {1}, loading..." -f $Name, $proc.Id) -ForegroundColor DarkGray

$client = New-Object System.Net.Http.HttpClient
$client.Timeout = [TimeSpan]::FromMinutes(30)
$ready = $false
while ($sw.Elapsed.TotalSeconds -lt $ReadyTimeout) {
    if ($proc.HasExited) { break }
    try {
        $r = $client.GetAsync("http://127.0.0.1:$Port/health").GetAwaiter().GetResult()
        if ([int]$r.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 700
}
$loadSec = [Math]::Round($sw.Elapsed.TotalSeconds, 1)

if (-not $ready) {
    Write-Host ("[{0}] FAILED to become ready in {1}s" -f $Name, $loadSec) -ForegroundColor Red
    $tail = ''
    foreach ($f in @($log, $errLog)) {
        if (Test-Path $f) { $tail += (Get-Content $f -Tail 12 | Out-String) }
    }
    Write-Host $tail
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    $line = "$Name,FAIL,$loadSec,,,," 
    Add-Content -Path (Join-Path $OutDir 'results.csv') -Value $line
    return
}

# what actually landed in VRAM
$vram = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '/'

function Invoke-Chat([string] $prompt, [int] $maxTokens) {
    $body = [ordered]@{
        model        = 'bench'
        messages     = @(@{ role = 'user'; content = $prompt })
        max_tokens   = $maxTokens
        temperature  = 0.0
        stream       = $true
        cache_prompt = $true
    } | ConvertTo-Json -Depth 8 -Compress
    $content = New-Object System.Net.Http.StringContent($body, [System.Text.Encoding]::UTF8, 'application/json')
    $req = New-Object System.Net.Http.HttpRequestMessage([System.Net.Http.HttpMethod]::Post, "http://127.0.0.1:$Port/v1/chat/completions")
    $req.Content = $content
    $w = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $client.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
    if ([int]$resp.StatusCode -ne 200) {
        $t = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        throw "HTTP $([int]$resp.StatusCode): $($t.Substring(0,[Math]::Min(300,$t.Length)))"
    }
    $st = $resp.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
    $rd = New-Object System.IO.StreamReader($st, [System.Text.Encoding]::UTF8)
    $chunks = 0; $ttft = -1; $text = New-Object System.Text.StringBuilder
    while (-not $rd.EndOfStream) {
        $line = $rd.ReadLine()
        if ([string]::IsNullOrEmpty($line) -or -not $line.StartsWith('data:')) { continue }
        $payload = $line.Substring(5).Trim()
        if ($payload -eq '[DONE]') { break }
        try { $evt = $payload | ConvertFrom-Json } catch { continue }
        if ($evt.choices -and $evt.choices.Count -gt 0) {
            $piece = $evt.choices[0].delta.content
            if ([string]::IsNullOrEmpty($piece)) { $piece = $evt.choices[0].delta.reasoning_content }
            if (-not [string]::IsNullOrEmpty($piece)) {
                if ($ttft -lt 0) { $ttft = $w.ElapsedMilliseconds }
                $chunks++
                [void]$text.Append($piece)
            }
        }
    }
    $w.Stop()
    $rd.Dispose()
    $genMs = $w.ElapsedMilliseconds - [Math]::Max($ttft, 0)
    $tps = if ($genMs -gt 0) { 1000.0 * $chunks / $genMs } else { 0 }
    return [pscustomobject]@{
        TtftMs  = $ttft
        TotalMs = $w.ElapsedMilliseconds
        Chunks  = $chunks
        Tps     = [Math]::Round($tps, 2)
        Text    = $text.ToString()
    }
}

$r1 = $null; $r2 = $null; $note = ''
try {
    $r1 = Invoke-Chat $Prompt $MaxTokens
    # second identical request: measures prompt-cache reuse (TTFT should collapse)
    $r2 = Invoke-Chat $Prompt 32
} catch {
    $note = $_.Exception.Message
}

$vramAfter = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '/'

# pull the interesting server lines
$kv = ''
foreach ($pat in @('n_ctx_slot', 'CUDA0 model buffer size', 'CUDA1 model buffer size', 'assigned to device CUDA1', 'graph splits', 'KV self size', 'out of memory')) {
    $m = Select-String -Path $log -Pattern $pat -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($m) { $kv += $m.Line.Trim() + ' | ' }
}

if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 500

if ($r1) {
    Write-Host ("[{0}] load {1}s | TTFT {2} ms | decode {3} chunk/s | cached-TTFT {4} ms | VRAM {5} MiB" -f `
        $Name, $loadSec, $r1.TtftMs, $r1.Tps, $(if ($r2) { $r2.TtftMs } else { -1 }), $vramAfter) -ForegroundColor Green
    $line = "{0},OK,{1},{2},{3},{4},{5},{6}" -f $Name, $loadSec, $r1.TtftMs, $r1.Tps, $(if ($r2) { $r2.TtftMs } else { -1 }), $vramAfter, $r1.Chunks
} else {
    Write-Host ("[{0}] request failed: {1}" -f $Name, $note) -ForegroundColor Red
    $line = "{0},REQFAIL,{1},,,,{2}," -f $Name, $loadSec, $vramAfter
}
Add-Content -Path (Join-Path $OutDir 'results.csv') -Value $line
if ($kv) { Add-Content -Path (Join-Path $OutDir 'results.csv') -Value ("   " + $kv) }
Write-Host ''
