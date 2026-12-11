[CmdletBinding()]
Param (
    [Parameter(Mandatory=$true)]
    [ValidateSet('On', 'Off')]
    [string]$Status,

    [Parameter(Mandatory=$true)]
    [ValidateSet('WiFi', 'Bluetooth')]
    [string]$Kind
)

# Load WinRT assembly
Add-Type -AssemblyName System.Runtime.WindowsRuntime

# Helper to handle asynchronous WinRT tasks
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | ? { 
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and 
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' 
})[0]

Function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}

# Ensure access to Radio API
[Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType=WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioAccessStatus, Windows.System.Devices, ContentType=WindowsRuntime] | Out-Null
Await ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus]) | Out-Null

# Get radios and find the specific one
$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])
$targetRadio = $radios | Where-Object { $_.Kind -eq $Kind }

if ($targetRadio) {
    [Windows.Devices.Radios.RadioState, Windows.System.Devices, ContentType=WindowsRuntime] | Out-Null
    Await ($targetRadio.SetStateAsync($Status)) ([Windows.Devices.Radios.RadioAccessStatus]) | Out-Null
    Write-Host "$Kind radio set to $Status"
} else {
    Write-Error "Could not find $Kind radio."
}
