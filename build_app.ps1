# Đóng gói hệ thống thành 2 ứng dụng .exe (dùng hằng ngày không cần gọi Python):
#   ChamCongKhuonMat.exe  - giao diện chấm công (nút bấm)
#   DangKyKhuonMat.exe    - giao diện đăng ký khuôn mặt
# Cách dùng (tại thư mục gốc repo):
#   .\build_app.ps1                 # cài PyInstaller (nếu thiếu) + đóng gói
#   .\build_app.ps1 -SkipInstall    # bỏ qua bước cài PyInstaller
# Kết quả: thư mục dist\FaceAttendanceApp\ (chép cả thư mục sang máy khác là chạy).
param([switch]$SkipInstall)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# 1) Chọn Python: ưu tiên .venv cạnh repo, nếu không có thì dùng python trên PATH
$Candidates = @(
    (Join-Path (Split-Path -Parent $Root) ".venv\Scripts\python.exe"),
    (Join-Path $Root ".venv\Scripts\python.exe")
)
$Py = $null
foreach ($c in $Candidates) { if (Test-Path $c) { $Py = $c; break } }
if (-not $Py) { $Py = "python" }
Write-Host "Python: $Py"

# 2) Cài PyInstaller (một lần)
if (-not $SkipInstall) {
    # PyInstaller/pip ghi log ra stderr; để ErrorActionPreference=Stop sẽ biến log thành lỗi,
    # nên tạm chuyển Continue rồi tự kiểm tra mã thoát.
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Py -m pip install --quiet pyinstaller
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($exitCode -ne 0) { throw "Không cài được PyInstaller (cần Internet lần đầu)" }
}

$AssetsDir = Join-Path $Root "assets"
$Icon = Join-Path $AssetsDir "logo_app.ico"
if (-not (Test-Path $Icon)) { throw "Thiếu logo ứng dụng: $Icon" }

$Common = @(
    "--noconfirm", "--clean", "--onefile", "--windowed",
    "--paths", $Root,
    "--collect-all", "insightface",
    "--collect-all", "onnxruntime",
    "--collect-all", "cv2",
    "--hidden-import", "PIL._tkinter_finder",
    "--hidden-import", "yaml",
    "--icon", $Icon,
    "--add-data", "$AssetsDir;assets",
    "--add-data", "$Root\configs;configs"
)

# 3) Đóng gói 2 file .exe
$Targets = @(
    @{ Name = "ChamCongKhuonMat"; Entry = "scripts\attendance_gui.py" },
    @{ Name = "DangKyKhuonMat";   Entry = "scripts\register_gui.py" }
)
foreach ($t in $Targets) {
    Write-Host "`n=== Đang đóng gói $($t.Name).exe ... ==="
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Py -m PyInstaller @Common --name $t.Name $t.Entry
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($exitCode -ne 0) { throw "Đóng gói $($t.Name) thất bại" }
}

# 4) Gom thành 1 thư mục ứng dụng: dist\FaceAttendanceApp\
$App = Join-Path $Root "dist\FaceAttendanceApp"
if (Test-Path $App) { Remove-Item $App -Recurse -Force }
New-Item -ItemType Directory -Force $App | Out-Null
Copy-Item (Join-Path $Root "dist\ChamCongKhuonMat.exe") $App
Copy-Item (Join-Path $Root "dist\DangKyKhuonMat.exe") $App
Copy-Item (Join-Path $Root "configs") (Join-Path $App "configs") -Recurse
Copy-Item $AssetsDir (Join-Path $App "assets") -Recurse
Copy-Item (Join-Path $Root "README.md") $App

# Model cho chạy offline: chỉ cần 2 file (phát hiện + nhận diện); thiếu thì app tự tải lần đầu
$ModelSrc = Join-Path $Root "models\models\buffalo_l"
$ModelDst = Join-Path $App "models\models\buffalo_l"
if (Test-Path $ModelSrc) {
    New-Item -ItemType Directory -Force $ModelDst | Out-Null
    foreach ($f in @("det_10g.onnx", "w600k_r50.onnx")) {
        $src = Join-Path $ModelSrc $f
        if (Test-Path $src) { Copy-Item $src $ModelDst }
    }
}

# 5) Nén thành 1 file zip để gửi / chép sang máy khác
$Zip = Join-Path $Root "dist\FaceAttendanceApp.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }
Write-Host "`n=== Đang nén $Zip ... ==="
Compress-Archive -Path $App -DestinationPath $Zip -CompressionLevel Optimal

Write-Host "`nXong! Ứng dụng: $App"
Write-Host "  - ChamCongKhuonMat.exe : chấm công (nút bấm)"
Write-Host "  - DangKyKhuonMat.exe   : đăng ký khuôn mặt"
Write-Host "  - File nén: $Zip"
Write-Host "Chép cả thư mục FaceAttendanceApp sang máy khác là chạy, không cần cài Python."
