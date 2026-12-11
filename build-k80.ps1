# build-k80.ps1 - build llama.cpp for Tesla K80 (Kepler, compute capability 3.7 = sm_37),
#                 with both K80s usable at the same time via layer split.
#
# Toolchain used on this machine:
#   * CUDA Toolkit 11.8  (last toolkit that still ships sm_35/sm_37 - CUDA 12 dropped Kepler)
#   * MSVC 14.44 (VS 2022 Build Tools), Ninja
#   * CMake 3.29
# The installed display driver is 472.12 (CUDA 11.4 family). CUDA minor-version compatibility
# guarantees CUDA 11.8 binaries keep working on a >= 450 driver, so nothing has to be upgraded.
#
# MSVC 14.44's STL refuses to compile with nvcc < 12.4, hence
#   -allow-unsupported-compiler  and  -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH.

[CmdletBinding()]
param(
    [string]$SourceDir = 'D:\llama.cpp-master',
    [string]$BuildDir  = 'D:\llama.cpp-master\build-k80',
    [string]$CudaRoot  = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8',
    [string]$VsRoot    = 'D:\VSBuildTools',
    [string]$CMakeExe  = 'D:\toolchain\cmake\cmake-3.29.6-windows-x86_64\bin\cmake.exe',
    [string]$NinjaDir  = 'D:\VSBuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja',
    [int]   $Jobs      = 0,
    [switch]$Reconfigure
)

$ErrorActionPreference = 'Stop'

$vcvars = Join-Path $VsRoot 'VC\Auxiliary\Build\vcvars64.bat'
foreach ($p in @($CMakeExe, (Join-Path $CudaRoot 'bin\nvcc.exe'), $vcvars, (Join-Path $NinjaDir 'ninja.exe'))) {
    if (-not (Test-Path $p)) { throw "missing toolchain component: $p" }
}
if (-not $Jobs -or $Jobs -lt 1) { $Jobs = [Environment]::ProcessorCount }

# import the MSVC environment (cl.exe, INCLUDE, LIB) into this process
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}

$env:CUDA_PATH          = $CudaRoot
$env:CUDAToolkit_ROOT   = $CudaRoot
$env:NVCC_PREPEND_FLAGS = '-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'
$env:PATH               = "$CudaRoot\bin;$NinjaDir;" + $env:PATH

Write-Host "== configure ==" -ForegroundColor Cyan
Write-Host "  source : $SourceDir"
Write-Host "  build  : $BuildDir"
Write-Host "  cuda   : $CudaRoot"
Write-Host "  msvc   : $VsRoot"
Write-Host "  jobs   : $Jobs"

if ($Reconfigure -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }

# GGML_CUDA_LEGACY_KEPLER pins CMAKE_CUDA_ARCHITECTURES=37 and switches off every kernel family
# that cannot be compiled for sm_37 (FlashAttention, NCCL, CUDA graphs, VMM, MMQ tuning).
& $CMakeExe -S $SourceDir -B $BuildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_CUDA_COMPILER="$CudaRoot\bin\nvcc.exe" `
    "-DCUDAToolkit_ROOT=$CudaRoot" `
    -DGGML_CUDA=ON `
    -DGGML_CUDA_LEGACY_KEPLER=ON `
    -DGGML_NATIVE=ON `
    -DGGML_OPENMP=ON `
    -DGGML_CCACHE=OFF `
    -DLLAMA_BUILD_TESTS=OFF `
    -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_SERVER=ON
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

Write-Host "== build ==" -ForegroundColor Cyan
& $CMakeExe --build $BuildDir -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }

$bin = Join-Path $BuildDir 'bin'
Write-Host ""
Write-Host "== done ==" -ForegroundColor Green
Get-ChildItem $bin -Filter '*.exe' | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}} | Format-Table -AutoSize
