# SR-Studio-Setup.exe 만들기 (.github/workflows/windows.yml이 실행). 결과: dist\SR-Studio-Setup.exe
param([string]$Version = "37.0", [string]$PythonVersion = "3.13.9")
$ErrorActionPreference = "Stop"; $ProgressPreference = "SilentlyContinue"
$PSNativeCommandUseErrorActionPreference = $true
$root = (Resolve-Path "$PSScriptRoot\..").Path
$dist = "$root\dist"; $stage = "$dist\stage"
if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
New-Item -ItemType Directory "$stage\app" -Force | Out-Null

# 1) 전용 Python (python.org 공식 NuGet 배포본: 폴더째 옮길 수 있다) + 고정 버전 패키지
Invoke-WebRequest "https://www.nuget.org/api/v2/package/python/$PythonVersion" -OutFile "$dist\python.zip"
Expand-Archive "$dist\python.zip" "$dist\nuget"
Move-Item "$dist\nuget\tools" "$stage\python"
& "$stage\python\python.exe" -m ensurepip
& "$stage\python\python.exe" -m pip install --no-warn-script-location -r "$root\requirements.txt"

# 2) 앱: git이 관리하는 파일 중 실행에 필요한 것만
$skip = '^(tests/|docs/|tools/|\.github/|\.devcontainer/|data/|selftest_|test_|pytest\.ini|packages\.txt|\.gitignore|windows/(build\.ps1|installer\.nsi|smoke\.ps1))'
git -C $root -c core.quotepath=off ls-files | Where-Object { $_ -notmatch $skip } | ForEach-Object {
    $to = Join-Path "$stage\app" $_
    New-Item -ItemType Directory (Split-Path $to) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $root $_) $to
}
Set-Content "$stage\app\VERSION.txt" $Version
# 자동 업데이트용: 코드만 담은 app.zip. ENV = Python·패키지·OCR 구성의 지문(달라지면 설치 파일로만 업데이트)
$lines = (Get-Content "$root\requirements.txt" | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -notmatch '^#' }) -join "`n"
$bytes = [Text.Encoding]::UTF8.GetBytes("$PythonVersion`n$lines`nshell-1")
$envId = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).Substring(0, 16).ToLower()
Set-Content "$stage\app\ENV.txt" $envId
[IO.Compression.ZipFile]::CreateFromDirectory("$stage\app", "$dist\app.zip")
$sha = (Get-FileHash "$dist\app.zip" -Algorithm SHA256).Hash.ToLower()
@{ version = $Version; env = $envId; sha256 = $sha } | ConvertTo-Json | Set-Content "$dist\latest.json"

# 3) OCR(tesseract, Apache-2.0): 그래프 눈금·스캔 PDF 읽기
$tess = "$env:ProgramFiles\Tesseract-OCR"
if (-not (Test-Path "$tess\tesseract.exe")) { choco install tesseract -y --no-progress | Out-Host }
New-Item -ItemType Directory "$stage\tesseract\tessdata" -Force | Out-Null
Copy-Item "$tess\tesseract.exe", "$tess\*.dll" "$stage\tesseract"
Copy-Item "$tess\tessdata\eng.traineddata", "$tess\tessdata\osd.traineddata" "$stage\tesseract\tessdata"
Copy-Item "$tess\tessdata\configs" "$stage\tesseract\tessdata" -Recurse
Get-ChildItem "$tess\doc" -Filter "LICENSE*" -ErrorAction SilentlyContinue | Copy-Item -Destination "$stage\tesseract"

# 4) 미리 컴파일해 첫 실행을 빠르게, 그다음 설치 파일로 묶기
& "$stage\python\python.exe" -m compileall -q -j 0 "$stage\python\Lib\site-packages" "$stage\app" | Out-Null
$nsis = "${env:ProgramFiles(x86)}\NSIS\makensis.exe"
if (-not (Test-Path $nsis)) { choco install nsis -y --no-progress | Out-Host }
& $nsis /V2 /INPUTCHARSET UTF8 "/DVERSION=$Version" "/DSTAGE=$stage" "/DOUT=$dist\SR-Studio-Setup.exe" "$PSScriptRoot\installer.nsi"
$mb = [math]::Round((Get-Item "$dist\SR-Studio-Setup.exe").Length / 1MB)
$full = [math]::Round((Get-ChildItem $stage -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "::notice::SR-Studio-Setup.exe $mb MB (installed $full MB)"
