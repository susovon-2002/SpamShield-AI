$ErrorActionPreference = 'Stop'
if (-not $env:ANDROID_HOME) {
    $candidateSdk = Join-Path $env:LOCALAPPDATA 'Android\Sdk'
    if (Test-Path $candidateSdk) { $env:ANDROID_HOME = $candidateSdk }
    else { throw 'Set ANDROID_HOME to the Android SDK directory.' }
}
if (-not $env:JAVA_HOME) {
    $javaCommand = Get-Command java -ErrorAction SilentlyContinue
    if ($javaCommand) { $env:JAVA_HOME = Split-Path (Split-Path $javaCommand.Source) }
}
$gradleCommand = Get-Command gradle -ErrorAction SilentlyContinue
if ($gradleCommand) { $gradle = $gradleCommand.Source }
else {
    $gradle = Join-Path $env:TEMP 'SpamShield-build-tools\gradle-8.11.1\bin\gradle.bat'
    if (-not (Test-Path $gradle)) { throw 'Gradle 8.11.1+ is required. Install Gradle and place gradle on PATH.' }
}
# OneDrive can mark generated AGP zip-cache directories read-only while syncing
# the Desktop workspace; Gradle then cannot replace its own package temp cache.
$packageTemp = Join-Path $PSScriptRoot '..\mobile_app\app\build\intermediates\incremental\packageDebug\tmp'
if (Test-Path -LiteralPath $packageTemp) {
    $packageItems = @((Get-Item -LiteralPath $packageTemp -Force)) + @(Get-ChildItem -LiteralPath $packageTemp -Force -Recurse)
    foreach ($packageItem in $packageItems) {
        $packageItem.Attributes = $packageItem.Attributes -band (-bnot [System.IO.FileAttributes]::ReadOnly)
    }
}
Push-Location (Join-Path $PSScriptRoot '..\mobile_app')
try { & $gradle assembleDebug; if ($LASTEXITCODE -ne 0) { throw "Gradle failed with exit code $LASTEXITCODE" } } finally { Pop-Location }
