<#
.SYNOPSIS
    Builds all 11 Zero-TRT, Zero-Triton SM89 CUDA and AVX2 native DLLs for vsgmfss_fortuna.
.DESCRIPTION
    Run from an x64 Native Tools Command Prompt for VS 2022 (or any shell with cl.exe and nvcc on PATH).
    Requires ZERO TensorRT headers, ZERO Triton, and ZERO CuPy.
.EXAMPLE
    .\scripts\build_dlls.ps1
    .\scripts\build_dlls.ps1 -Arch sm_89
#>
param(
    [string]$Arch = "sm_89"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$rtDir = Join-Path $repoRoot "vsgmfss_fortuna\realtime"
$buildDir = Join-Path $rtDir ".cache\sm89_build"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

Write-Host "Target CUDA architecture: $Arch (Zero TensorRT / Zero Triton)" -ForegroundColor Cyan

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

    Write-Host "[1/11] Building plane_copy.dll (AVX2)..." -ForegroundColor Green
    & cl.exe /nologo /O2 /arch:AVX2 /LD /MD (Join-Path $rtDir "plane_copy.cpp") /Fe:plane_copy.dll
    if ($LASTEXITCODE) { throw "cl.exe failed for plane_copy.dll ($LASTEXITCODE)" }
    Copy-Item -Force plane_copy.dll $rtDir

    $cudaTargets = @(
        @{ Name = "projection.dll";                    Src = @("projection.cu");        Extra = @() },
        @{ Name = "native_projection.dll";             Src = @("native_projection.cu"); Extra = @() },
        @{ Name = "native_projection_interleaved.dll"; Src = @("native_projection.cu"); Extra = @("-DGMFSS_INTERLEAVED") },
        @{ Name = "encoder_l2_engine.dll";             Src = @("encoder_l2_engine.cu"); Extra = @() },
        @{ Name = "feature_l2_engine.dll";             Src = @("feature_l2_engine.cu"); Extra = @() },
        @{ Name = "metric_l2_engine.dll";              Src = @("metric_l2_engine.cu");  Extra = @() },
        @{ Name = "cuda_fa2.dll";                      Src = @("cuda_fa2.cu");          Extra = @() },
        @{ Name = "motion_sm89.dll";                   Src = @("motion_sm89.cu");       Extra = @() },
        @{ Name = "gridnet_l2_engine.dll";             Src = @("gridnet_l2_engine.cu"); Extra = @() },
        @{ Name = "tail_yuv_fused.dll";                Src = @("tail_yuv_fused.cu");    Extra = @() }
    )

    $idx = 2
    foreach ($t in $cudaTargets) {
        Write-Host "[$idx/11] Building $($t.Name)..." -ForegroundColor Green
        $srcs = $t.Src | ForEach-Object { Join-Path $rtDir $_ }
        & nvcc @($t.Extra) @nvccCommon @srcs -o $t.Name
        if ($LASTEXITCODE) { throw "nvcc failed for $($t.Name) ($LASTEXITCODE)" }
        Copy-Item -Force $t.Name $rtDir
        $idx++
    }

    Write-Host "`nAll 11 Zero-TRT SM89 native DLLs built cleanly into $rtDir" -ForegroundColor Cyan
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}
