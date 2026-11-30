$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
try {
    $buildDir = Join-Path $PSScriptRoot '.build'
    New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
    $env:TEMP = $buildDir
    $env:TMP = $buildDir
    $binary = Join-Path $buildDir 'projection.dll'
    nvcc -std=c++17 -O3 -shared -Xcompiler /MD,/wd4819 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 projection.cu -o $binary
    if ($LASTEXITCODE) { throw "nvcc returned $LASTEXITCODE" }
    Copy-Item -LiteralPath $binary -Destination (Join-Path $PSScriptRoot 'projection.dll') -Force
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}

