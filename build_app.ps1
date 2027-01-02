# Đóng gói hệ thống thành MỘT ứng dụng .exe duy nhất (dùng hằng ngày không cần gọi Python):
#   ChamCongKhuonMat.exe  - 1 cửa sổ gồm 2 tab: Chấm công + Đăng ký khuôn mặt
#                           (dùng chung model SCRFD+ArcFace, camera và DB)
# Cách dùng (tại thư mục gốc repo):
#   .\build_app.ps1                 # cài PyInstaller (nếu thiếu) + đóng gói
#   .\build_app.ps1 -SkipInstall    # bỏ qua bước cài PyInstaller
# Kết quả: thư mục dist\FaceAttendanceApp\ (chép cả thư mục sang máy khác là chạy).
param([switch]$SkipInstall)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# 0) Dọn bản cũ tách rời (DangKyKhuonMat.exe) để chỉ còn đúng 1 ứng dụng duy nhất
$OldArtifacts = @(
    (Join-Path $Root "dist\DangKyKhuonMat.exe"),
    (Join-Path $Root "DangKyKhuonMat.spec"),
    (Join-Path $Root "build\DangKyKhuonMat")
)
foreach ($old in $OldArtifacts) {
    if (Test-Path $old) {
        Remove-Item $old -Recurse -Force
        Write-Host "Đã xóa bản cũ: $old"
    }
}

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

# 3) Đóng gói ỨNG DỤNG HỢP NHẤT (1 file .exe duy nhất: Chấm công + Đăng ký khuôn mặt)
$Name = "ChamCongKhuonMat"
Write-Host "`n=== Đang đóng gói $Name.exe (Chấm công + Đăng ký khuôn mặt) ... ==="
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $Py -m PyInstaller @Common --name $Name "scripts\app_gui.py"
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($exitCode -ne 0) { throw "Đóng gói $Name thất bại" }

# 4) Gom thành 1 thư mục ứng dụng: dist\FaceAttendanceApp\
$App = Join-Path $Root "dist\FaceAttendanceApp"
if (Test-Path $App) { Remove-Item $App -Recurse -Force }
New-Item -ItemType Directory -Force $App | Out-Null
Copy-Item (Join-Path $Root "dist\$Name.exe") $App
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

# 6) Dọn file trung gian để thư mục gọn: chỉ giữ dist\FaceAttendanceApp\ + FaceAttendanceApp.zip
$Cleanup = @(
    (Join-Path $Root "dist\$Name.exe"),
    (Join-Path $Root "$Name.spec"),
    (Join-Path $Root "build\$Name")
)
foreach ($item in $Cleanup) {
    if (Test-Path $item) { Remove-Item $item -Recurse -Force }
    }

Write-Host "`nXong! Ứng dụng: $App"
Write-Host "  - $Name.exe : 1 ứng dụng duy nhất gồm Chấm công + Đăng ký khuôn mặt"
Write-Host "  - File nén: $Zip"
Write-Host "Chép cả thư mục FaceAttendanceApp sang máy khác là chạy, không cần cài Python."
