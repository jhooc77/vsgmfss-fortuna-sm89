<#
.SYNOPSIS
    Builds all SM89 CUDA, TensorRT IPluginV3, and AVX2 native DLLs for vsgmfss_fortuna.
.DESCRIPTION
    Run from an x64 Native Tools Command Prompt for VS 2022 (or any shell with cl.exe and nvcc on PATH).
    Auto-detects TensorRT headers from -TensorRTInclude, $env:TENSORRT_ROOT, PATH, or standard install paths.
.EXAMPLE
    .\scripts\build_dlls.ps1
    .\scripts\build_dlls.ps1 -TensorRTInclude "C:\TensorRT-10.14.1.48\include" -Arch sm_89
#>
param(
    [string]$TensorRTInclude = "",
    [string]$Arch = "sm_89"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$rtDir = Join-Path $repoRoot "vsgmfss_fortuna\realtime"
$buildDir = Join-Path $rtDir ".cache\sm89_build"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

function Resolve-TensorRTInclude {
    param([string]$Explicit)
    if ($Explicit -and (Test-Path (Join-Path $Explicit "NvInferRuntime.h"))) {
        return $Explicit
    }
    $candidates = @()
    if ($env:TENSORRT_ROOT) {
        $candidates += (Join-Path $env:TENSORRT_ROOT "include")
    }
    foreach ($entry in ($env:PATH -split ";")) {
        if ($entry -and $entry -match "TensorRT") {
            $parent = Split-Path -Parent $entry
            $candidates += (Join-Path $parent "include")
        }
    }
    $candidates += @(
        "C:\Program Files\NVIDIA GPU Computing Toolkit\TensorRT\include",
        "C:\TensorRT\include"
    )
    foreach ($dir in $candidates) {
        if ($dir -and (Test-Path (Join-Path $dir "NvInferRuntime.h"))) {
            return $dir
        }
    }
    throw "Could not find NvInferRuntime.h. Pass -TensorRTInclude <path-to-TensorRT\include> or set `$env:TENSORRT_ROOT."
}

$trtInc = Resolve-TensorRTInclude -Explicit $TensorRTInclude
Write-Host "Using TensorRT headers: $trtInc" -ForegroundColor Cyan
Write-Host "Target CUDA architecture: $Arch" -ForegroundColor Cyan

$computeArch = $Arch -replace "^sm_", "compute_"
$nvccCommon = @(
    "-std=c++17", "-O3", "-shared",
    "-Xcompiler", "/MD,/utf-8,/wd4819",
    "-gencode", "arch=$computeArch,code=$Arch",
    "-gencode", "arch=$computeArch,code=$computeArch"
)

$oldTemp = $env:TEMP
$oldTmp = $env:TMP
Push-Location -LiteralPath $buildDir
try {
    $env:TEMP = $buildDir
    $env:TMP = $buildDir

    Write-Host "[1/9] Building plane_copy.dll (AVX2)..." -ForegroundColor Green
    & cl.exe /nologo /O2 /arch:AVX2 /LD /MD (Join-Path $rtDir "plane_copy.cpp") /Fe:plane_copy.dll
    if ($LASTEXITCODE) { throw "cl.exe failed for plane_copy.dll ($LASTEXITCODE)" }
    Copy-Item -Force plane_copy.dll $rtDir

    $cudaTargets = @(
        @{ Name = "native_projection.dll";             Src = @("native_projection.cu");                     Extra = @() },
        @{ Name = "native_projection_interleaved.dll"; Src = @("native_projection.cu");                     Extra = @("-DGMFSS_INTERLEAVED") },
        @{ Name = "cuda_fa2.dll";                      Src = @("cuda_fa2.cu");                              Extra = @() },
        @{ Name = "metric_l2_engine.dll";              Src = @("metric_l2_engine.cu");                      Extra = @() },
        @{ Name = "feature_l2_engine.dll";             Src = @("feature_l2_engine.cu");                     Extra = @() },
        @{ Name = "tail_yuv_fused.dll";                Src = @("tail_yuv_fused.cu");                        Extra = @() },
        @{ Name = "encoder_in_plugin.dll";             Src = @("encoder_in_plugin.cu", "encoder_in_plugin.cpp"); Extra = @("-I$trtInc") },
        @{ Name = "gridnet_up_plugin.dll";             Src = @("gridnet_up_plugin.cu", "gridnet_up_plugin.cpp"); Extra = @("-I$trtInc") }
    )

    $idx = 2
    foreach ($t in $cudaTargets) {
        Write-Host "[$idx/9] Building $($t.Name)..." -ForegroundColor Green
        $srcs = $t.Src | ForEach-Object { Join-Path $rtDir $_ }
        & nvcc @($t.Extra) @nvccCommon @srcs -o $t.Name
        if ($LASTEXITCODE) { throw "nvcc failed for $($t.Name) ($LASTEXITCODE)" }
        Copy-Item -Force $t.Name $rtDir
        $idx++
    }

    Write-Host "`nAll 9 native DLLs built cleanly into $rtDir" -ForegroundColor Cyan
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}
