# Speech-to-text benchmark for a fresh Windows 10/11 or Server 2019+ machine (64-bit, PowerShell 5.1 or newer).
# Installs Git, Node.js and uv (with Python) into C:\stt-benchmark\tools, clones the repository and runs bench.py.
# Nothing is added to PATH. Delete C:\stt-benchmark to remove everything except the two items named in the README.
#
#   powershell -ExecutionPolicy Bypass -File run-windows.ps1            full run
#   powershell -ExecutionPolicy Bypass -File run-windows.ps1 -Quick     short test run
param(
    [switch]$Quick,
    [switch]$NoPrompt,
    [string]$Root = "C:\stt-benchmark",
    [string]$Repo = "https://github.com/mgulbazilyas/STT-evaluation.git"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # the progress bar makes downloads very slow in PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }
function Get-File($url, $file) {
    for ($i = 1; $i -le 3; $i++) {
        try { Invoke-WebRequest -Uri $url -OutFile $file -UseBasicParsing; return }
        catch { if ($i -eq 3) { throw "Download failed: $url - $($_.Exception.Message)" }; Start-Sleep -Seconds 3 }
    }
}

if (-not [Environment]::Is64BitOperatingSystem) { throw "64-bit Windows is required." }
$tools = Join-Path $Root "tools"
$app = Join-Path $Root "repo"
$tmp = Join-Path $Root "tmp"
New-Item -ItemType Directory -Force -Path $tools, $tmp | Out-Null
$drive = (Get-Item $Root).PSDrive
if ($drive.Free -lt 15GB) { Write-Warning ("Only {0:N0} GB free on drive {1}. About 15 GB is recommended." -f ($drive.Free / 1GB), $drive.Name) }

Step "Visual C++ runtime"
if (Test-Path "$env:WINDIR\System32\msvcp140.dll") { Write-Host "already installed" }
else {
    Get-File "https://aka.ms/vs/17/release/vc_redist.x64.exe" "$tmp\vc_redist.x64.exe"
    $p = Start-Process "$tmp\vc_redist.x64.exe" -ArgumentList "/install", "/quiet", "/norestart" -Verb RunAs -Wait -PassThru
    if ($p.ExitCode -notin 0, 1638, 3010) { throw "Visual C++ runtime setup failed (exit code $($p.ExitCode))" }
}

Step "Git"
$git = Join-Path $tools "git\cmd\git.exe"
if (-not (Test-Path $git)) {
    $rel = Invoke-RestMethod "https://api.github.com/repos/git-for-windows/git/releases/latest" -UseBasicParsing
    $asset = $rel.assets | Where-Object { $_.name -match '^MinGit-[\d.]+-64-bit\.zip$' } | Select-Object -First 1
    if (-not $asset) { throw "MinGit download not found" }
    Get-File $asset.browser_download_url "$tmp\git.zip"
    Expand-Archive "$tmp\git.zip" (Join-Path $tools "git") -Force
}
& $git --version; Check "Git"

Step "Node.js"
$node = Join-Path $tools "node"
if (-not (Test-Path "$node\node.exe")) {
    $base = "https://nodejs.org/dist/latest-v24.x"
    Get-File "$base/SHASUMS256.txt" "$tmp\node.txt"
    $line = Select-String -Path "$tmp\node.txt" -Pattern 'node-v[\d.]+-win-x64\.zip$' | Select-Object -First 1
    $hash, $name = $line.Line -split '\s+'
    Get-File "$base/$name" "$tmp\node.zip"
    if ((Get-FileHash "$tmp\node.zip" -Algorithm SHA256).Hash -ne $hash) { throw "Node.js download is damaged (checksum mismatch)" }
    Expand-Archive "$tmp\node.zip" $tmp -Force
    Move-Item (Join-Path $tmp ($name -replace '\.zip$', '')) $node
}
$env:PATH = "$node;$(Split-Path $git);$env:PATH"
& "$node\node.exe" --version; Check "Node.js"

Step "uv (installs Python by itself)"
$uv = Join-Path $tools "uv\uv.exe"
if (-not (Test-Path $uv)) {
    $env:UV_INSTALL_DIR = Join-Path $tools "uv"
    $env:UV_NO_MODIFY_PATH = "1"
    Get-File "https://astral.sh/uv/install.ps1" "$tmp\uv-install.ps1"
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$tmp\uv-install.ps1"; Check "uv setup"
}
& $uv --version; Check "uv"

Step "Repository"
if (Test-Path "$app\.git") { & $git -C $app pull --ff-only; Check "git pull" }
else { & $git clone --depth 1 $Repo $app; Check "git clone" }

# keep every download inside $Root
$env:UV_CACHE_DIR = Join-Path $Root "cache\uv"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root "cache\python"
$env:HF_HOME = Join-Path $Root "cache\huggingface"
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $Root "cache\playwright"
$env:npm_config_cache = Join-Path $Root "cache\npm"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONUTF8 = "1"

Step "Private samples"
$private = Join-Path $app "private"
$zip = Join-Path $Root "private-samples.zip"
if (-not (Test-Path "$private\audio\*.wav")) {
    if (-not (Test-Path $zip) -and -not $NoPrompt) {
        Write-Host "Copy private-samples.zip to: $zip" -ForegroundColor Yellow
        Read-Host "Press Enter when it is there (or press Enter without it to use the synthetic samples)" | Out-Null
    }
    if (Test-Path $zip) { Expand-Archive $zip $private -Force }
}
if (Test-Path "$private\audio\*.wav") { Write-Host "using your private samples" }
else { Write-Host "no private samples found, using the synthetic ones" }

Step "Browser app"
Push-Location "$app\web"
try {
    & "$node\npm.cmd" ci --no-audit --no-fund; Check "npm ci"
    & "$node\node.exe" scripts/prepare-assets.mjs; Check "prepare assets"
    & "$node\npx.cmd" vite build --logLevel warn; Check "vite build"
} finally { Pop-Location }

Step "Benchmark (first run downloads about 5 GB; a slow CPU can need an hour or more)"
Push-Location $app
try {
    $extra = @()
    if ($Quick) { $extra += "--quick" }
    & $uv run bench.py @extra; Check "Benchmark"
} finally { Pop-Location }

Write-Host ""
Write-Host "Done. Report: $app\results\REPORT.md" -ForegroundColor Green
Write-Host "results\raw.json contains transcripts: keep it private."
