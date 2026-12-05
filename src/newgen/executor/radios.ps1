# List or switch Windows radios (Wi-Fi, Bluetooth) through the WinRT radio API (no admin needed).
# Usage: radios.ps1                      -> one line per radio: Kind=State
#        radios.ps1 -Kind Bluetooth -State Off
param([string]$Kind = "", [string]$State = "")
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $type) {
    $task = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op))
    $task.Wait(-1) | Out-Null
    $task.Result
}
[Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioAccessStatus, Windows.System.Devices, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioState, Windows.System.Devices, ContentType = WindowsRuntime] | Out-Null
Await ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus]) | Out-Null
$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) `
    ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])
if ($Kind -and $State) {
    $matched = @($radios | Where-Object { $_.Kind -eq $Kind })
    if ($matched.Count -eq 0) { Write-Output "NONE"; exit 0 }
    foreach ($r in $matched) {
        $result = Await ($r.SetStateAsync($State)) ([Windows.Devices.Radios.RadioAccessStatus])
        Write-Output "$($r.Kind)=$result"
    }
} else {
    foreach ($r in $radios) { Write-Output "$($r.Kind)=$($r.State)" }
}
