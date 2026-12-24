<#
.SYNOPSIS
    Configure Windows Defender Firewall rules for GPUmesh (ARCHITECTURE_v2.1.md §19.2).
.DESCRIPTION
    Applies or removes inbound TCP firewall rules for GPUmesh Coordinator and/or Node listeners.
    Per §19.2, rules are restricted to Private and Domain profiles (never Public) and scoped to
    AllowedSubnet (default: LocalSubnet).
.PARAMETER Role
    Target host role: coordinator, node, or all (default: all).
.PARAMETER AllowedSubnet
    RemoteAddress subnet/CIDR allowed to reach the listeners (default: LocalSubnet).
.PARAMETER Profile
    Firewall profiles to apply rules on. Restricted to Private and Domain (default: Private,Domain).
.PARAMETER Action
    Whether to apply or remove the rules: apply or remove (default: apply).
.PARAMETER DryRun
    Print exact NetFirewallRule commands without requiring elevation or modifying host rules.
#>
[CmdletBinding()]
param(
    [ValidateSet("coordinator", "node", "all")]
    [string]$Role = "all",

    [string]$AllowedSubnet = "LocalSubnet",

    [ValidateSet("Private", "Domain")]
    [string[]]$Profile = @("Private", "Domain"),

    [ValidateSet("apply", "remove")]
    [string]$Action = "apply",

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($AllowedSubnet)) {
    throw "AllowedSubnet must not be empty."
}

foreach ($p in $Profile) {
    if ($p -notin @("Private", "Domain")) {
        throw "Invalid profile '$p'. Per §19.2, GPUmesh never opens ports on the Public profile."
    }
}

$CoordinatorRules = @(
    @{ DisplayName = "GPUmesh Coordinator REST"; LocalPort = "8443" },
    @{ DisplayName = "GPUmesh Artifact Server"; LocalPort = "8444" },
    @{ DisplayName = "GPUmesh Control gRPC"; LocalPort = "9443" },
    @{ DisplayName = "GPUmesh Enrollment"; LocalPort = "9444" }
)

$NodeRules = @(
    @{ DisplayName = "GPUmesh Data Plane"; LocalPort = "50100-50199" }
)

$SelectedRules = @()
if ($Role -eq "coordinator" -or $Role -eq "all") {
    $SelectedRules += $CoordinatorRules
}
if ($Role -eq "node" -or $Role -eq "all") {
    $SelectedRules += $NodeRules
}

$ProfileCsv = ($Profile -join ",")

if (-not $DryRun) {
    $CurrentIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $Principal = New-Object Security.Principal.WindowsPrincipal($CurrentIdentity)
    if (-not $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Error "Administrator privileges are required to modify Windows Firewall rules. Re-run elevated or pass -DryRun."
        exit 1
    }
}

foreach ($Rule in $SelectedRules) {
    $Name = $Rule.DisplayName
    $Port = $Rule.LocalPort

    if ($Action -eq "apply") {
        $CmdText = "New-NetFirewallRule -DisplayName `"$Name`" -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -RemoteAddress $AllowedSubnet -Profile $ProfileCsv"
        if ($DryRun) {
            Write-Output "[DryRun] $CmdText"
        }
        else {
            Get-NetFirewallRule -DisplayName $Name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
            New-NetFirewallRule `
                -DisplayName $Name `
                -Direction Inbound `
                -Action Allow `
                -Protocol TCP `
                -LocalPort $Port `
                -RemoteAddress $AllowedSubnet `
                -Profile $Profile | Out-Null
            Write-Output "Applied rule: $Name (TCP $Port, RemoteAddress=$AllowedSubnet, Profile=$ProfileCsv)"
        }
    }
    else {
        $CmdText = "Remove-NetFirewallRule -DisplayName `"$Name`""
        if ($DryRun) {
            Write-Output "[DryRun] $CmdText"
        }
        else {
            Remove-NetFirewallRule -DisplayName $Name -ErrorAction SilentlyContinue
            Write-Output "Removed rule: $Name"
        }
    }
}
