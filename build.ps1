# =============================================================================
#  Build attn_wmma.dll for sm_70 (Volta / V100).
#
#  Two hard-won constraints, do not remove:
#    1. nvcc must be CUDA 12.x. CUDA 13 dropped sm_70 offline compilation.
#       (CUDA_PATH on this machine points at an empty v11.8 shell - ignore it.)
#    2. vcvars64.bat MUST be called with -vcvars_ver=14.44 (or any <= 14.44).
#       VS18's default MSVC 14.51 makes nvcc 12.9's cudafe++ die with
#       0xC0000005 ACCESS_VIOLATION on even an empty kernel. Passing -ccbin
#       alone does NOT help: the header search path comes from vcvars.
#
#  Overrides:  $env:WMMA_NVCC  /  $env:WMMA_VCVARS  /  $env:WMMA_MSCVER
# =============================================================================
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$src  = Join-Path $root "csrc\attn_wmma.cu"
$out  = Join-Path $root "attn_wmma.dll"

# ---- pick nvcc: highest installed CUDA 12.x (13.x cannot target sm_70) ----
$nvcc = $env:WMMA_NVCC
if (-not $nvcc) {
    $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $base) {
        $cand = Get-ChildItem $base -Directory |
            Where-Object { $_.Name -match '^v(\d+)\.(\d+)$' -and [int]$Matches[1] -le 12 } |
            Where-Object { Test-Path (Join-Path $_.FullName "bin\nvcc.exe") } |
            Sort-Object { [version]($_.Name.TrimStart('v')) } -Descending
        if ($cand) { $nvcc = Join-Path $cand[0].FullName "bin\nvcc.exe" }
    }
}
if (-not $nvcc -or -not (Test-Path $nvcc)) {
    throw "找不到 CUDA 12.x 的 nvcc.exe。CUDA 13 已移除 sm_70，请安装 CUDA 12.x，或设置环境变量 WMMA_NVCC 指定路径。"
}

# ---- pick vcvars64.bat ----
$vcvars = $env:WMMA_VCVARS
if (-not $vcvars) {
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($inst) {
            $p = Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $p) { $vcvars = $p }
        }
    }
}
if (-not $vcvars) {
    foreach ($ver in @("18", "2022", "2019")) {
        foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise")) {
            $p = "C:\Program Files (x86)\Microsoft Visual Studio\$ver\$ed\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $p) { $vcvars = $p; break }
        }
        if ($vcvars) { break }
    }
}
if (-not $vcvars -or -not (Test-Path $vcvars)) { throw "找不到 vcvars64.bat，请安装 VS Build Tools，或设置环境变量 WMMA_VCVARS 指定路径。" }

# ---- pick MSVC toolset <= 14.44 ----
$mscver = $env:WMMA_MSCVER
if (-not $mscver) {
    $tools = Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $vcvars))) "Tools\MSVC"
    if (Test-Path $tools) {
        $ok = Get-ChildItem $tools -Directory |
            Where-Object { $_.Name -match '^\d+\.\d+' } |
            Where-Object { [version]($_.Name -replace '^(\d+\.\d+).*$', '$1') -le [version]"14.44" } |
            Sort-Object { [version]($_.Name -replace '^(\d+\.\d+).*$', '$1') } -Descending
        if ($ok) { $mscver = ($ok[0].Name -replace '^(\d+\.\d+).*$', '$1') }
    }
    if (-not $mscver) { $mscver = "14.44" }
}

Write-Host "nvcc   : $nvcc"
Write-Host "vcvars : $vcvars"
Write-Host "MSVC   : $mscver"

$nvccArgs = '-O3 -arch=sm_70 -allow-unsupported-compiler -Xptxas -v -Xcompiler "/O2" -shared'
$cmd = 'call "' + $vcvars + '" -vcvars_ver=' + $mscver + ' >nul && "' + $nvcc + '" ' + $nvccArgs +
       ' -o "' + $out + '" "' + $src + '"'
cmd /c $cmd 2>&1
if ($LASTEXITCODE -ne 0) { throw "编译失败 exit=$LASTEXITCODE" }
if (-not (Test-Path $out)) { throw "编译结束但没有产物" }
"OK -> $out"
