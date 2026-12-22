# Install TorrentAI on Windows x64.
param(
    [Parameter(Mandatory = $true)][string]$Binary,
    [string]$Prefix = "C:\TorrentAI",
    [string]$Role = "both",
    [string]$Coordinator = "",
    [string]$Name = "",
    [switch]$DownloadParser
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Prefix | Out-Null
Copy-Item -Force $Binary (Join-Path $Prefix "torrentai.exe")
$exe = Join-Path $Prefix "torrentai.exe"
$config = Join-Path $Prefix "torrentai.toml"

if ($Coordinator -ne "") {
    $init = @("init", "--data-dir", $Prefix, "--role", $Role, "--coordinator", $Coordinator, "--nodemon", $Coordinator)
    if ($Name -ne "") { $init += @("--name", $Name) }
    & $exe @init
} else {
    & $exe init --machine loopback --data-dir $Prefix
}

& $exe --config $config runtime install
& $exe --config $config models install-fixture
if ($DownloadParser) {
    & $exe --config $config models download --role parser
}

Write-Host "Installed $exe"
Write-Host "Start: $exe --config $config node"
Write-Host "Trust a peer: $exe --config $config trust <ed25519-hex>"
Write-Host "Uninstall: Remove-Item -Recurse -Force $Prefix"
