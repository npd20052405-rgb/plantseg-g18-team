$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$assets = @(
    @{path='data/raw/plantseg.zip'; uri='https://zenodo.org/records/17719108/files/plantseg.zip?download=1';
      sha='cbdfb273eb26fea93fda52bbfe4766cc31881feb3a1202b13e4d85e8a4c0bcfa'},
    @{path='weights/g18/resnet34-b627a593.pth'; uri='https://download.pytorch.org/models/resnet34-b627a593.pth';
      sha='b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f'}
)
foreach ($asset in $assets) {
    $file = Join-Path $root $asset.path
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $file) -Force
    if (-not (Test-Path -LiteralPath $file)) {
        $part = "$file.part"
        if (-not (Test-Path -LiteralPath $part) -or (Get-FileHash -LiteralPath $part).Hash -ine $asset.sha) {
            curl.exe --fail --location --show-error --retry 3 --continue-at - --output $part $asset.uri
            if ($LASTEXITCODE -ne 0) { throw "Download interrupted for $($asset.path). Re-run to resume." }
        }
        if ((Get-FileHash -LiteralPath $part).Hash -ine $asset.sha) { throw "SHA-256 mismatch: $part" }
        Move-Item -LiteralPath $part -Destination $file
    }
    if ((Get-FileHash -LiteralPath $file).Hash -ine $asset.sha) { throw "SHA-256 mismatch: $file" }
    Write-Output "Verified $($asset.path)"
}
