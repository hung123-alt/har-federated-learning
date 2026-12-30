# Chay Claude Code review + nang cap test trong cua so PowerShell rieng ngoai Cursor.
# Khong can nhap key (da luu trong env User). Khong commit/push.
$ErrorActionPreference = "Stop"
Set-Location "D:\dowload\har-federated-learning"

$prompt = @'
Ban la @ClaudeCode. Nhiem vu: review va nang cap code repo D:\dowload\har-federated-learning cho Do an co so De tai 06 (UCI HAR + Federated Learning).
Pham vi DUOC PHEP sua: tests/test_har_data.py va them docs/code-review.md.
KHONG sua har_data.py, scripts/*, README.md, docs/week1-plan.md, docs/theory-checklist.md. KHONG commit/push.
Lam cac viec sau:
1. Doc toan bo code hien co. Chi ra 3-5 diem manh va 3-5 rui ro/loi co the xay ra khi chuyen sang MLP/FedAvg (ghi ro ten file + so dong).
2. Nang cap tests/test_har_data.py thanh bo test CHAY DUOC BANG `python tests/test_har_data.py` KHONG CAN pytest (dung unittest hoac assert). Kiem tra: shape 561, chuyen nhan 1-6 -> 0-5, khong trung subject train/test, phat hien sai so dong; co the tao du lieu tam bang temporary directory.
3. Viet docs/code-review.md bang tieng Viet, than thien, co bang diem manh / rui ro va de xuat cu the cho tuan 2-3: MLP 561-64-6 (36.358 tham so), tach validation theo nguoi, seed 42, khong dung test de chinh tham so.
4. Chay that `python tests/test_har_data.py` va bao ket qua that (so test pass/fail).
Khong luu API key/token vao file hay Cognee. Tra loi ngan gon bang tieng Viet.
'@

& claude -p $prompt --allowedTools "Read,Write,Edit,Bash" --max-turns 10
Write-Host "`n=== CLAUDE XONG. exit=$LASTEXITCODE ===" -ForegroundColor Cyan
Write-Host "Quay lai Cursor bao 'xong', minh se kiem chung diff va push len GitHub."
