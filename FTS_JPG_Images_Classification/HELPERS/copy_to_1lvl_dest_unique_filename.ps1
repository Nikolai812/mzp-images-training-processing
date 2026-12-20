
param(
    [Parameter(Mandatory = $true)]
    [string]$SourceDirectory,

    [Parameter(Mandatory = $true)]
    [string]$DestinationDirectory
)

$ErrorActionPreference = "Stop"

# Resolve paths relative to the script location
if (-not [System.IO.Path]::IsPathRooted($SourceDirectory)) {
    $SourceDirectory = Join-Path $PSScriptRoot $SourceDirectory
}

if (-not [System.IO.Path]::IsPathRooted($DestinationDirectory)) {
    $DestinationDirectory = Join-Path $PSScriptRoot $DestinationDirectory
}

# Convert to absolute paths
$SourceDirectory = [System.IO.Path]::GetFullPath($SourceDirectory)
$DestinationDirectory = [System.IO.Path]::GetFullPath($DestinationDirectory)

if (-not (Test-Path -LiteralPath $SourceDirectory -PathType Container)) {
    throw "Source directory does not exist: $SourceDirectory"
}

# Create destination directory if necessary
if (-not (Test-Path -LiteralPath $DestinationDirectory)) {
    New-Item -ItemType Directory -Path $DestinationDirectory -Force | Out-Null
}

# Ensure source path ends with a directory separator
$SourcePrefix = $SourceDirectory.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

# Find all files recursively
$Files = Get-ChildItem -LiteralPath $SourceDirectory -File -Recurse

$CopiedCount = 0

foreach ($File in $Files) {

    # Get relative path starting from the source directory
    $RelativePath = $File.FullName.Substring($SourcePrefix.Length)

    # Replace directory separators with underscores
    $RelativePath = $RelativePath -replace '[\\/]', '_'

    # Construct destination filename
    $DestinationFileName = $RelativePath
    $DestinationPath = Join-Path $DestinationDirectory $DestinationFileName

    # Prevent overwriting existing files
    if (Test-Path -LiteralPath $DestinationPath) {

        $BaseName = [System.IO.Path]::GetFileNameWithoutExtension($DestinationFileName)
        $Extension = [System.IO.Path]::GetExtension($DestinationFileName)

        $Counter = 1

        do {
            $DestinationFileName = "${BaseName}_$Counter$Extension"
            $DestinationPath = Join-Path $DestinationDirectory $DestinationFileName
            $Counter++
        }
        while (Test-Path -LiteralPath $DestinationPath)
    }

    # Copy file
    Copy-Item -LiteralPath $File.FullName -Destination $DestinationPath

    Write-Host "Copied:"
    Write-Host "  Source      : $($File.FullName)"
    Write-Host "  Destination : $DestinationPath"
    Write-Host ""

    $CopiedCount++
}

Write-Host "======================================"
Write-Host "Finished!"
Write-Host "Files copied: $CopiedCount"
Write-Host "Source      : $SourceDirectory"
Write-Host "Destination : $DestinationDirectory"
Write-Host "======================================"
