# 만든 설치 파일을 실제로 설치·실행·종료·재설치·제거해 본다.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..").Path
$setup = "$root\dist\SR-Studio-Setup.exe"
$inst = "$env:LOCALAPPDATA\Programs\SR Studio"
$env:SRSTUDIO_HOME = "$env:RUNNER_TEMP\한글 사용자\SR Studio"      # 한글·공백 경로
$env:SRSTUDIO_IDLE_SECONDS = "15"
$state = "$env:SRSTUDIO_HOME\run.json"
$lnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "SR Studio.lnk"
$env:SRSTUDIO_NO_UPDATE = "1"                                        # 공개된 판이 아니라 방금 만든 판을 시험한다
function Fail($m) {
    if (Test-Path "$env:SRSTUDIO_HOME\srstudio.log") { Get-Content "$env:SRSTUDIO_HOME\srstudio.log" -Tail 15 | ForEach-Object { Write-Host "::error::log: $_" } }
    Write-Host "::error::$m"; exit 1
}
function Port { if (Test-Path $state) { (Get-Content $state -Raw | ConvertFrom-Json).port } }
function Up($p) { try { $p -and (Invoke-WebRequest "http://127.0.0.1:$p/_stcore/health" -TimeoutSec 3).StatusCode -eq 200 } catch { $false } }
function WaitUp($sec) { foreach ($i in 1..$sec) { if (Up (Port)) { return $i }; Start-Sleep 1 }; Fail "서버가 $sec 초 안에 켜지지 않음" }

Start-Process $setup "/S" -Wait
if (-not (Test-Path $lnk)) { Fail "바탕화면 바로가기 없음" }

# 1) 바로가기로 실행 → 창이 연결되고 → 창을 닫으면 스스로 꺼진다
Start-Process $lnk
$sec = WaitUp 180; $p = Port
$addr = (Get-NetTCPConnection -LocalPort $p -State Listen).LocalAddress | Select-Object -Unique
if ("$addr" -ne "127.0.0.1") { Fail "외부에 열림: $addr" }
Start-Sleep 15
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
[System.Drawing.Graphics]::FromImage($bmp).CopyFromScreen(0, 0, 0, 0, $b.Size)
$bmp.Save("$root\dist\screen.png")
if (-not (Get-Process msedge -ErrorAction SilentlyContinue)) { Fail "Edge 창이 열리지 않음" }
if (-not (Up $p)) { Fail "창이 열려 있는데 서버가 꺼짐" }
Start-Process $lnk; Start-Sleep 5                                   # 두 번째 실행은 같은 서버를 쓴다
if ((Port) -ne $p) { Fail "두 번째 실행이 서버를 또 켬" }
Get-Process msedge | Stop-Process -Force
Start-Sleep 35
if (Up $p) { Fail "창을 닫아도 서버가 남아 있음" }

# 2) 실행 중에 업데이트 설치 → 데이터 유지, 다시 켜짐
New-Item -ItemType Directory "$env:SRSTUDIO_HOME\projects\keep" -Force | Out-Null
Set-Content "$env:SRSTUDIO_HOME\projects\keep\project.json" '{"name":"keep"}'
Start-Process $lnk; WaitUp 90 | Out-Null
Start-Process $setup "/S" -Wait
if (Up $p) { Fail "업데이트 때 서버가 안 꺼짐" }
Start-Process $lnk; WaitUp 90 | Out-Null

# 2-1) 자동 업데이트: 새 버전을 받아 바뀌고, 켜지지 않는 버전은 되돌린다
function Close2 { Get-Process msedge -ErrorAction SilentlyContinue | Stop-Process -Force; & "$inst\python\python.exe" "$inst\app\windows\launcher.py" --stop; Start-Sleep 2 }
function Publish($ver, $break) {
    $s = "$env:RUNNER_TEMP\up"; Remove-Item $s -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory "$s\x" -Force | Out-Null
    Expand-Archive "$root\dist\app.zip" "$s\x"
    Set-Content "$s\x\VERSION.txt" $ver
    if ($break) { (Get-Content "$s\x\windows\launcher.py" -Raw) -replace 'def serve\(port: int\) -> None:', "def serve(port: int) -> None:`n    os._exit(3)" | Set-Content "$s\x\windows\launcher.py" }
    [IO.Compression.ZipFile]::CreateFromDirectory("$s\x", "$s\app.zip")
    $i = Get-Content "$root\dist\latest.json" -Raw | ConvertFrom-Json
    $i.version = $ver; $i.sha256 = (Get-FileHash "$s\app.zip" -Algorithm SHA256).Hash.ToLower()
    $i | ConvertTo-Json | Set-Content "$s\latest.json"
}
$env:SRSTUDIO_NO_UPDATE = ""
$env:SRSTUDIO_UPDATE_URL = ([uri]"$env:RUNNER_TEMP\up").AbsoluteUri
Close2; Publish "99.1" $false
Start-Process $lnk; WaitUp 120 | Out-Null
if ((Get-Content "$inst\app\VERSION.txt").Trim() -ne "99.1") { Fail "자동 업데이트가 안 됨" }
Close2; Publish "99.2" $true
Start-Process $lnk; WaitUp 180 | Out-Null
if ((Get-Content "$inst\app\VERSION.txt").Trim() -ne "99.1") { Fail "켜지지 않는 버전에서 되돌아오지 않음" }
if (-not (Test-Path "$env:SRSTUDIO_HOME\projects\keep\project.json")) { Fail "업데이트하면서 데이터가 지워짐" }
Close2; $env:SRSTUDIO_NO_UPDATE = "1"
Write-Host "::notice::자동 업데이트·되돌리기 확인"

# 3) 설치된 Python·앱·OCR로 기존 테스트 실행(그림 기준 비교·저장소 규칙은 Linux CI 담당)
$t = "$env:RUNNER_TEMP\t"; Copy-Item "$inst\app" $t -Recurse; Copy-Item "$root\tests" "$t\tests" -Recurse
Copy-Item "$root\test_*.py", "$root\selftest_*.py", "$root\pytest.ini" $t; Copy-Item "$root\tools", "$root\docs" $t -Recurse
$py = "$inst\python\python.exe"
& $py -m pip install -q --target "$env:RUNNER_TEMP\pt" pytest==9.1.1 reportlab==5.0.1
$old = $env:PATH; $env:PATH = "$inst\tesseract;$old"; $env:TESSDATA_PREFIX = "$inst\tesseract\tessdata"
$env:PYTHONPATH = "$env:RUNNER_TEMP\pt"; $env:PYTHONUTF8 = "1"
Push-Location $t
$ocr = & $py -c "import io,re,pypdfium2 as f,pytesseract as t; im=f.PdfDocument('tests/app/fixtures/two_col.pdf')[0].render(scale=200/72).to_pil().convert('L'); b=io.BytesIO(); im.save(b,format='PDF',resolution=200); import pdf_analyzer as P; print(t.get_tesseract_version(), ascii(P._ocr_pages(b.getvalue())[0][:300]))"
Write-Host "::notice::OCR $ocr"
& $py -m pytest -q -p no:warnings -rfE --ignore=tests/test_harness_rules.py --ignore=tests/test_figure_golden.py 2>&1 | Tee-Object "$env:RUNNER_TEMP\pt.log"
$code = $LASTEXITCODE; Pop-Location
Select-String "$env:RUNNER_TEMP\pt.log" -Pattern "^(FAILED|ERROR) |^E  " | Select-Object -First 40 | ForEach-Object { Write-Host "::error::$($_.Line)" }
Write-Host "::notice::$(Get-Content "$env:RUNNER_TEMP\pt.log" -Tail 1)"
if ($code -ne 0) { Fail "Windows 테스트 실패" }
$env:PATH = $old; Remove-Item Env:PYTHONPATH

# 4) 제거 → 프로그램은 사라지고 데이터는 남는다
Get-Process msedge -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Process "$inst\uninstall.exe" "/S _?=$inst" -Wait
if (Test-Path "$inst\app") { Fail "제거 후 파일이 남음" }
if (Test-Path $lnk) { Fail "제거 후 바로가기가 남음" }
if (-not (Test-Path "$env:SRSTUDIO_HOME\projects\keep\project.json")) { Fail "제거하면서 데이터가 지워짐" }
Write-Host "::notice::설치·실행·종료·업데이트·제거 확인 완료 (첫 실행 $sec 초)"
