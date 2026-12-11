# test-k80.ps1 - measure what actually happens on a llama-server request.
#
# Why you need this: "I sent hi and nothing came back for 10 minutes" cannot be
# diagnosed from the outside. This script separates the three phases:
#   1. HTTP round trip + queueing        -> connect
#   2. prompt eval (prefill)             -> time to first token (TTFT)
#   3. token generation                  -> tokens/s
# Run it twice in a row: the second run should have a much lower TTFT because the
# prompt cache reuses the identical prefix. If TTFT stays high, prompt caching is
# off and every request re-prefills the whole system prompt.
#
# Usage:
#   .\test-k80.ps1
#   .\test-k80.ps1 -Base http://127.0.0.1:8080 -MaxTokens 128 -Repeats 2
#   .\test-k80.ps1 -Prompt "write a python quicksort" -Stream
#
# ASCII-only on purpose: cmd.exe and PowerShell 5.1 mangle non-ASCII in .ps1.

[CmdletBinding()]
param(
    [string] $Base      = 'http://127.0.0.1:8080',
    [string] $Prompt    = '',           # default: ni hao, built from code points
    [string] $Model     = '',           # default: whatever /v1/models returns
    [int]    $MaxTokens = 256,
    [int]    $Repeats   = 2,
    [string] $PromptFile = '',
    [switch] $NoStream
)

$ErrorActionPreference = 'Stop'
if (-not [string]::IsNullOrEmpty($PromptFile)) {
    if (-not (Test-Path $PromptFile)) { throw "missing prompt file $PromptFile" }
    $Prompt = Get-Content $PromptFile -Raw
}
if ([string]::IsNullOrEmpty($Prompt)) { $Prompt = [string][char]0x4F60 + [string][char]0x597D }

Add-Type -AssemblyName System.Net.Http

$handler = New-Object System.Net.Http.HttpClientHandler
$client  = New-Object System.Net.Http.HttpClient($handler)
$client.Timeout = [TimeSpan]::FromMinutes(60)

function Get-Json([string] $url) {
    try {
        $r = $client.GetAsync($url).GetAwaiter().GetResult()
        return [pscustomobject]@{ Status = [int]$r.StatusCode; Body = $r.Content.ReadAsStringAsync().GetAwaiter().GetResult() }
    } catch {
        return [pscustomobject]@{ Status = -1; Body = $_.Exception.Message }
    }
}

Write-Host ''
Write-Host '== 1. server reachable? ==' -ForegroundColor Cyan
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$h = Get-Json "$Base/health"
$sw.Stop()
Write-Host ("   GET /health          {0}  ({1:N0} ms)  {2}" -f $h.Status, $sw.ElapsedMilliseconds, $h.Body)

$m = Get-Json "$Base/v1/models"
Write-Host ("   GET /v1/models       {0}" -f $m.Status)
if ($m.Status -eq 200) {
    try {
        $mj = $m.Body | ConvertFrom-Json
        foreach ($item in $mj.data) {
            if ([string]::IsNullOrEmpty($Model)) { $Model = $item.id }
            Write-Host ("     model id: {0}   ctx: {1}" -f $item.id, $item.meta.n_ctx_train)
        }
    } catch { Write-Host "   (could not parse /v1/models)" }
}
if ($h.Status -ne 200) {
    Write-Host ''
    Write-Host '   server is not answering -> client waits forever.' -ForegroundColor Red
    Write-Host '   check: is the console window still open, did it print "listening on",'
    Write-Host '          is the port the same one the client uses?'
    return
}

if ([string]::IsNullOrEmpty($Model)) { $Model = 'default' }

function Send-Chat([bool] $stream, [string] $prompt, [int] $maxTokens) {
    $body = [ordered]@{
        model       = $Model
        messages    = @(@{ role = 'user'; content = $prompt })
        max_tokens  = $maxTokens
        temperature = 0.0
        stream      = $stream
        cache_prompt = $true
    } | ConvertTo-Json -Depth 8 -Compress

    $content = New-Object System.Net.Http.StringContent($body, [System.Text.Encoding]::UTF8, 'application/json')
    $req = New-Object System.Net.Http.HttpRequestMessage([System.Net.Http.HttpMethod]::Post, "$Base/v1/chat/completions")
    $req.Content = $content

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $client.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
    $status = [int]$resp.StatusCode

    if (-not $stream) {
        $txt = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        $sw.Stop()
        return [pscustomobject]@{ Status = $status; TtftMs = $sw.ElapsedMilliseconds; TotalMs = $sw.ElapsedMilliseconds; Chunks = 0; Text = $txt; Usage = $null }
    }

    $streamObj = $resp.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
    $reader = New-Object System.IO.StreamReader($streamObj, [System.Text.Encoding]::UTF8)
    $chunks = 0
    $chars = 0
    $ttft = -1
    $sb = New-Object System.Text.StringBuilder
    while (-not $reader.EndOfStream) {
        $line = $reader.ReadLine()
        if ([string]::IsNullOrEmpty($line)) { continue }
        if (-not $line.StartsWith('data:')) { continue }
        $payload = $line.Substring(5).Trim()
        if ($payload -eq '[DONE]') { break }
        try { $evt = $payload | ConvertFrom-Json } catch { continue }
        if ($null -ne $evt.choices -and $evt.choices.Count -gt 0) {
            $piece = $evt.choices[0].delta.content
            if (-not [string]::IsNullOrEmpty($piece)) {
                if ($ttft -lt 0) { $ttft = $sw.ElapsedMilliseconds }
                $chunks++
                [void]$sb.Append($piece)
            }
        }
    }
    $sw.Stop()
    $reader.Dispose()
    return [pscustomobject]@{ Status = $status; TtftMs = $ttft; TotalMs = $sw.ElapsedMilliseconds; Chunks = $chunks; Text = $sb.ToString(); Usage = $null }
}

$mode = if ($NoStream) { 'no stream (worst case: nothing renders until the end)' } else { 'stream (tokens appear as they are produced)' }
Write-Host ''
Write-Host ("== 2. chat completions, {0} ==" -f $mode) -ForegroundColor Cyan

for ($i = 1; $i -le $Repeats; $i++) {
    $r = Send-Chat (-not $NoStream) $Prompt $MaxTokens
    if ($r.Status -ne 200) {
        Write-Host ("   run {0}: HTTP {1}" -f $i, $r.Status) -ForegroundColor Red
        Write-Host ("   body: {0}" -f $r.Text.Substring(0, [Math]::Min(400, $r.Text.Length)))
        continue
    }
    $genSec = ($r.TotalMs - [Math]::Max($r.TtftMs, 0)) / 1000.0
    $tps = if ($genSec -gt 0) { [Math]::Round($r.Chunks / $genSec, 2) } else { 0 }
    Write-Host ("   run {0}: TTFT {1,7:N0} ms | total {2,7:N0} ms | chunks {3,4} | {4} chunk/s" -f $i, $r.TtftMs, $r.TotalMs, $r.Chunks, $tps)
    if ($NoStream) {
        try {
            $uj = $r.Text | ConvertFrom-Json
            Write-Host ("           prompt_tokens {0} | completion_tokens {1}" -f $uj.usage.prompt_tokens, $uj.usage.completion_tokens)
            if ($uj.usage.completion_tokens -gt 0) {
                Write-Host ("           whole request: {0:N2} token/s end to end" -f (1000.0 * $uj.usage.completion_tokens / $r.TotalMs))
            }
            $preview = $uj.choices[0].message.content
            if ($preview) { Write-Host ("           reply: {0}" -f ($preview -replace '\s+', ' ').Substring(0, [Math]::Min(160, ($preview -replace '\s+', ' ').Length))) }
        } catch { }
    } else {
        $preview = ($r.Text -replace '\s+', ' ')
        Write-Host ("           reply: {0}" -f $preview.Substring(0, [Math]::Min(160, $preview.Length)))
    }
}

Write-Host ''
Write-Host '== 3. how to read this ==' -ForegroundColor Cyan
Write-Host '   TTFT high (> 60 s) with short prompt  -> prefill is the bottleneck: raise -Ubatch, lower -Ctx.'
Write-Host '   TTFT high only on the first run        -> prompt cache worked, later runs reuse the prefix.'
Write-Host '   TTFT high every run with the same text -> cache_prompt is off or the client rewrites the prefix.'
Write-Host '   chunk/s ~3.5 (Q4_0 ~4.7)               -> generation ceiling of a 27B 2.5bit/4bit model on Kepler.'
Write-Host '   chunks arrive but the app shows nothing -> the app is not using stream=true, or buffers the whole reply.'
Write-Host ''
