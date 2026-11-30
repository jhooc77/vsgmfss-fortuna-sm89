param([switch]$Interleaved)
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot '.cache/native_build'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
Push-Location -LiteralPath $dir
try {
    $env:TEMP = $dir
    $env:TMP = $dir
    $source = Join-Path $PSScriptRoot 'native_projection.cu'
    $defines = @()
    $library = 'native_projection.dll'
    if ($Interleaved) {
        $defines = @('-DGMFSS_INTERLEAVED')
        $library = 'native_projection_interleaved.dll'
    }
    nvcc @defines -std=c++17 -O3 -shared -Xcompiler /MD,/wd4819 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 $source -o $library
    if ($LASTEXITCODE) { throw "nvcc returned $LASTEXITCODE" }
    Copy-Item -LiteralPath $library -Destination $PSScriptRoot -Force
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}
