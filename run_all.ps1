# Tüm derin öğrenme deneyleri: 3 model x 3 seed, ardından değerlendirme.
# Yarıda kalırsa aynı komutla tekrar çalıştırın: biten koşular atlanır, yarım kalan --resume ile sürer.
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
$ErrorActionPreference = "Continue"  # stderr uyarıları durdurmasın; hata $LASTEXITCODE ile yakalanır
$env:PYTHONUTF8 = "1"  # Windows konsolunda Türkçe çıktı için
$py = ".venv\Scripts\python"
$models = @("mobilenetv3", "cnn", "resnet50")
$seeds = @(0, 1, 2)
New-Item -ItemType Directory -Force results\logs | Out-Null

foreach ($m in $models) {
    foreach ($s in $seeds) {
        if (Test-Path "results\${m}_seed$s.json") { Write-Host "atla: $m seed $s"; continue }
        Write-Host "=== $m seed $s ==="
        $extra = @()
        if ($m -eq "cnn") { $extra += "--no_pretrained" }
        & $py -m src.train --model $m --seed $s --resume @extra 2>&1 | Tee-Object -Append "results\logs\${m}_seed$s.log"
        if ($LASTEXITCODE -ne 0) { throw "$m seed $s başarısız" }
    }
}

& $py -m src.evaluate
foreach ($m in $models) { & $py -m src.gradcam --model $m --seed 0 }
if (Test-Path "data\AFM_v1\extracted\annotated_bounding_box_hpwren\images") { & $py -m src.eval_afm }
