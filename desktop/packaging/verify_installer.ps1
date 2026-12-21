# Use a disposable Windows user/VM with no existing Bite Alignment installation.
[CmdletBinding()]
param(
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version = '1.1.0',
    [switch]$Reinstall
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$setup = (Get-Item -LiteralPath (Join-Path $root "installer\BiteAlignment_Setup_v$Version.exe")).FullName
$reg = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BiteAlignment.Research_is1'
$links = @('Programs','DesktopDirectory') | ForEach-Object {
    Join-Path ([Environment]::GetFolderPath($_)) 'Bite Alignment.lnk'
}
if (Test-Path -LiteralPath $reg) { throw 'Existing installation. Use a separate test account.' }
foreach ($link in $links) {
    if (Test-Path -LiteralPath $link) { throw "Existing shortcut: $link" }
}
# A running portable copy is independent of the unique test path.

$work = Join-Path ([IO.Path]::GetTempPath()) ('교합 설치 확인 ' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $work
$target = Join-Path $work 'Bite Alignment'
$exe = Join-Path $target 'BiteAlignment.exe'
$uninstall = Join-Path $target 'unins000.exe'
$logDir = Join-Path $root 'build\installer-check'
$null = New-Item -ItemType Directory -Path $logDir -Force
$flags = @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/SP-')
$installArgs = $flags + @('/LANG=korean','/NOCLOSEAPPLICATIONS','/NORESTARTAPPLICATIONS',('/DIR="' + $target + '"'),'/TASKS="startmenuicon,desktopicon"')
$originalTemp = $env:TEMP
$originalTmp = $env:TMP

function Invoke-TestProcess([string]$Program, [string[]]$Options) {
    $process = Start-Process -FilePath $Program -ArgumentList $Options -WorkingDirectory $work -WindowStyle Hidden -Wait -PassThru
    if ($process.ExitCode -ne 0) { throw "$Program exited with code $($process.ExitCode). Logs: $logDir" }
}

function Test-Registration {
    $entry = Get-ItemProperty -LiteralPath $reg -ErrorAction SilentlyContinue
    return ($null -ne $entry -and $entry.InstallLocation.TrimEnd('\') -eq $target)
}

try {
    $env:TEMP = $work
    $env:TMP = $work
    Write-Output "Testing $setup in $target"
    Invoke-TestProcess $setup ($installArgs + ('/LOG="' + $logDir + '\install.log"'))
    if (-not (Test-Registration)) { throw 'Unexpected install location or missing registration' }
    if ((Get-ItemProperty -LiteralPath $reg).DisplayVersion -ne $Version) { throw 'Version mismatch' }
    $shell = New-Object -ComObject WScript.Shell
    foreach ($link in $links) {
        if (!(Test-Path -LiteralPath $link) -or $shell.CreateShortcut($link).TargetPath -ne $exe) {
            throw "Shortcut mismatch: $link"
        }
    }
    Write-Output 'User registration and both shortcuts OK'
    if ($Reinstall) {
        Invoke-TestProcess $setup ($installArgs + ('/LOG="' + $logDir + '\reinstall.log"'))
        if (-not (Test-Registration)) { throw 'Reinstallation changed the install location' }
        Write-Output 'Same-version reinstall OK'
    }
    $source = Join-Path $root 'dist\1.1.0\BiteAlignment'
    $files = @(Get-ChildItem -LiteralPath $source -File -Recurse)
    foreach ($file in $files) {
        if ($file.Extension -in '.pyo', '.pyc') { continue }
        $dest = Join-Path $target $file.FullName.Substring($source.Length+1)
        if ((Get-Item -LiteralPath $dest).Length -ne $file.Length) { throw "File size mismatch: $dest" }
    }
    foreach ($relative in @('BiteAlignment.exe','weights\bite_garf.safetensors')) {
        $expected = (Get-FileHash -LiteralPath (Join-Path $source $relative)).Hash
        if ((Get-FileHash -LiteralPath (Join-Path $target $relative)).Hash -ne $expected) {
            throw "SHA256 mismatch: $relative"
        }
    }
    Write-Output "Payload file sizes and program/model hashes OK ($($files.Count) files)"
    Invoke-TestProcess $exe @('--self-test')
    $report = Get-Content -LiteralPath (Join-Path $work 'BiteAlignment-selftest.json') -Raw | ConvertFrom-Json
    if (!$report.ok) { throw 'Application self-test failed' }
    Write-Output "Installed app self-test OK ($($report.device))"
} finally {
    $env:TEMP = $originalTemp
    $env:TMP = $originalTmp
    if ((Test-Registration) -and (Test-Path -LiteralPath $uninstall -PathType Leaf)) {
        Invoke-TestProcess $uninstall ($flags + ('/LOG="' + $logDir + '\uninstall.log"'))
    }
}
foreach ($item in ($links + @($reg,$exe,$uninstall,(Join-Path $target 'weights\bite_garf.safetensors')))) {
    if (Test-Path -LiteralPath $item) { throw "Uninstall left $item" }
}
Write-Output 'Uninstall OK'
