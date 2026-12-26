<#
.SYNOPSIS
GPUmesh v2.1 cluster launcher for Windows PowerShell.

.DESCRIPTION
Starts CoordinatorMain (HTTP/SSE + mTLS NodeControl), an mTLS artifact_server.py,
and N enrolled gpumesh-worker-daemon workers. Press Ctrl+C to stop all processes.

.EXAMPLE
.\run_v2_cluster.ps1 -ArtifactRoot "D:\GPU Project\GPUmesh\models"

.EXAMPLE
.\run_v2_cluster.ps1 -ArtifactRoot ".\models" -Workers 4 -HttpPort 8080 -MtlsPort 8443 -ArtifactPort 8444
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$ArtifactRoot,
    [int]$Workers = 4,
    [int]$HttpPort = 8080,
    [int]$MtlsPort = 8443,
    [int]$ArtifactPort = 8444,
    [int]$TotalLayers = 4,
    [ValidateSet("mock", "llama")]
    [string]$Mode = "mock",
    [string]$MockWorker = "",
    [string]$Daemon = "",
    [string]$BuildDir = "",
    [string]$ClassesDir = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
Set-Location $RepoRoot

$MsysBin = "C:\msys64\ucrt64\bin"
if (Test-Path $MsysBin) {
    $env:PATH = "$MsysBin;$env:PATH"
}

if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $RepoRoot "compute-engine\build"
}
if ([string]::IsNullOrWhiteSpace($ClassesDir)) {
    $ClassesDir = Join-Path $RepoRoot "backend\gpumesh-server\target\local-classes"
}
if ([string]::IsNullOrWhiteSpace($MockWorker)) {
    $MockWorker = Join-Path $BuildDir "gpumesh_mock_worker.exe"
}
if ([string]::IsNullOrWhiteSpace($Daemon)) {
    $Daemon = Join-Path $BuildDir "gpumesh-worker-daemon.exe"
}
$ArtifactServer = Join-Path $RepoRoot "infrastructure\scripts\artifact_server.py"

$ArtifactRoot = (Resolve-Path $ArtifactRoot).Path
if (-not (Test-Path (Join-Path $ClassesDir "com\gpumesh\CoordinatorMain.class"))) {
    throw "Java classes missing: $ClassesDir (compile backend/gpumesh-server first)"
}
if (-not (Test-Path $Daemon)) { throw "Worker daemon not found: $Daemon" }
if (-not (Test-Path $MockWorker)) { throw "Mock worker not found: $MockWorker" }
if (-not (Test-Path $ArtifactServer)) { throw "Artifact server not found: $ArtifactServer" }

$RunDir = Join-Path ([System.IO.Path]::GetTempPath()) ("gpumesh_cluster_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
$SockDir = Join-Path ([System.IO.Path]::GetTempPath()) ("gmv2_" + [System.Diagnostics.Process]::GetCurrentProcess().Id)
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
New-Item -ItemType Directory -Force -Path $SockDir | Out-Null

$BaseUrl = "http://127.0.0.1:$HttpPort"
$script:ChildPids = @()
$script:Started = $false

function Stop-ChildProcess([int]$ProcessId) {
    try {
        $p = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
        if ($null -ne $p) {
            & taskkill /F /T /PID $ProcessId 2>&1 | Out-Null
        }
    } catch { }
}

function Invoke-JsonPost([string]$Url, [string]$Body) {
    return Invoke-RestMethod -Method Post -Uri $Url -ContentType "application/json" -Body $Body -TimeoutSec 10
}

try {
    $coordOut = Join-Path $RunDir "coordinator.out.log"
    $coordErr = Join-Path $RunDir "coordinator.err.log"
    $coordArgs = @(
        "-cp", $ClassesDir, "com.gpumesh.CoordinatorMain",
        "--host", "127.0.0.1", "--port", "$HttpPort",
        "--mode", $Mode, "--workers", "4", "--total-layers", "$TotalLayers",
        "--mtls-port", "$MtlsPort"
    )
    if ($Mode -eq "mock") {
        $coordArgs += @("--mock-worker", $MockWorker)
    }
    Write-Host "[cluster] starting CoordinatorMain ($Mode mode, http=$HttpPort, mtls=$MtlsPort)"
    $coord = Start-Process -FilePath "java" -ArgumentList $coordArgs -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $coordOut -RedirectStandardError $coordErr -PassThru -WindowStyle Hidden
    $script:ChildPids += $coord.Id
    $script:Started = $true

    $ready = $false
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $deadline) {
        if ($coord.HasExited) {
            throw "CoordinatorMain exited early: $(Get-Content $coordErr -ErrorAction SilentlyContinue | Select-Object -Last 10)"
        }
        try {
            Invoke-RestMethod -Method Get -Uri "$BaseUrl/api/v1/cluster/status" -TimeoutSec 2 | Out-Null
            $ready = $true
            break
        } catch { Start-Sleep -Milliseconds 250 }
    }
    if (-not $ready) { throw "CoordinatorMain did not become ready" }
    Write-Host "[cluster] CoordinatorMain ready at $BaseUrl"

    $identityDirs = @()
    for ($i = 1; $i -le $Workers; $i++) {
        $minted = Invoke-JsonPost "$BaseUrl/api/v1/nodes/enrollment-tokens" '{"createdBy":"run_v2_cluster"}'
        $idDir = Join-Path $RunDir "identity_$i"
        $identityDirs += $idDir
        $enrollOut = & $Daemon enroll `
            --coordinator "127.0.0.1:$HttpPort" `
            --token $minted.token `
            --ca-pin $minted.caFingerprintSha256 `
            --node-name "cluster-node-$i" `
            --platform "v2-cluster-script" `
            --identity-dir $idDir 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) { throw "Enrollment failed for worker ${i}: $enrollOut" }
        $match = [regex]::Match($enrollOut, "Enrolled node:\s*(\S+)")
        if (-not $match.Success) { throw "Cannot parse enrolled node id for worker ${i}: $enrollOut" }
        $nodeId = $match.Groups[1].Value.Trim()

        $daemonOut = Join-Path $RunDir "daemon_$i.out.log"
        $daemonErr = Join-Path $RunDir "daemon_$i.err.log"
        $sockPath = Join-Path $SockDir "d$i.sock"
        $daemonArgs = @(
            "run",
            "--socket-path", $sockPath,
            "--worker-exe", $MockWorker,
            "--identity-dir", $idDir,
            "--coordinator-mtls", "127.0.0.1:$MtlsPort",
            "--ca-pin", $minted.caFingerprintSha256,
            "--node-name", $nodeId
        )
        $daemonProc = Start-Process -FilePath $Daemon -ArgumentList $daemonArgs -WorkingDirectory $RepoRoot `
            -RedirectStandardOutput $daemonOut -RedirectStandardError $daemonErr -PassThru -WindowStyle Hidden
        $script:ChildPids += $daemonProc.Id
        Write-Host "[cluster] enrolled cluster-node-$i -> $nodeId"
    }

    # Self-signed serverAuth certificate for the artifact HTTPS endpoint; client
    # certificates are verified against the Coordinator cluster CA.
    $artCrt = Join-Path $RunDir "artifact_server.crt.pem"
    $artKey = Join-Path $RunDir "artifact_server.key.pem"
    $openssl = (Get-Command openssl -ErrorAction SilentlyContinue)
    if ($null -eq $openssl) { throw "openssl CLI is required to mint the artifact server certificate" }
    & openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes `
        -keyout $artKey -out $artCrt -days 1 -subj "/CN=127.0.0.1" `
        -addext "subjectAltName=IP:127.0.0.1" `
        -addext "extendedKeyUsage=serverAuth" `
        -addext "keyUsage=digitalSignature" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Failed to generate artifact server certificate" }

    $artCa = Join-Path $identityDirs[0] "ca.crt.pem"
    $artOut = Join-Path $RunDir "artifact.out.log"
    $artErr = Join-Path $RunDir "artifact.err.log"
    $python = (Get-Command python -ErrorAction SilentlyContinue)
    if ($null -eq $python) { $python = Get-Command python3 -ErrorAction SilentlyContinue }
    if ($null -eq $python) { throw "python is required to run artifact_server.py" }
    $artArgs = @(
        $ArtifactServer, "--root", $ArtifactRoot, "--host", "127.0.0.1", "--port", "$ArtifactPort", "--quiet",
        "--tls-cert", $artCrt, "--tls-key", $artKey, "--tls-ca", $artCa,
        "--require-spiffe-prefix", "spiffe://gpumesh/gpumesh-local/node/"
    )
    $artProc = Start-Process -FilePath $python.Source -ArgumentList $artArgs -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $artOut -RedirectStandardError $artErr -PassThru -WindowStyle Hidden
    $script:ChildPids += $artProc.Id
    Start-Sleep -Milliseconds 500

    Write-Host "[cluster] artifact mTLS server: https://127.0.0.1:$ArtifactPort"
    Write-Host "[cluster] workers: $Workers  log dir: $RunDir"
    Write-Host "[cluster] press Ctrl+C to stop"
    while (-not $coord.HasExited) { Start-Sleep -Seconds 1 }
    throw "CoordinatorMain exited unexpectedly: $(Get-Content $coordErr -ErrorAction SilentlyContinue | Select-Object -Last 10)"
}
finally {
    if ($script:Started) {
        Write-Host "[cluster] stopping workers and servers..."
        [array]::Reverse($script:ChildPids)
        foreach ($procId in $script:ChildPids) { Stop-ChildProcess $procId }
        Write-Host "[cluster] stopped. Logs: $RunDir"
    }
}
