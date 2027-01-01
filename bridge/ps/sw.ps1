# SOLIDWORKS COM helper for the CAD bridge. Prints ONE JSON object to stdout.
# Usage: sw.ps1 -Action info|export|list|set [-Path out.step] [-Name D1@Sketch1] [-Value 12.5] [-Document C:\part.SLDPRT]
# Written from the public SOLIDWORKS API docs (own code, not derived from SolidPilot).
param([string]$Action, [string]$Path, [string]$Name, [double]$Value, [string]$Document)
$ErrorActionPreference = 'Stop'
$T = [Diagnostics.Stopwatch]::StartNew(); $ms = [ordered]@{}; $last = 0.0   # ms per stage of this call, returned as `ms`
function Lap($k) { $now = $T.Elapsed.TotalMilliseconds; $script:ms[$k] = [math]::Round($now - $script:last, 1); $script:last = $now }
[Console]::OutputEncoding = [Text.Encoding]::UTF8
function Out-Json($o) { $o | ConvertTo-Json -Compress -Depth 6 }
function Fail($m) { Out-Json @{ error = $m }; exit 0 }

# SOLIDWORKS's type library is not found by PowerShell's COM adapter ("Element not found"), so every call goes through IDispatch InvokeMember.
$BF = [Reflection.BindingFlags]
function C($o, $m, [object[]]$a = @()) { [System.__ComObject].InvokeMember($m, $BF::InvokeMethod -bor $BF::GetProperty, $null, $o, $a) }   # call a method / read a property
function S($o, $m, $v) { [void][System.__ComObject].InvokeMember($m, $BF::SetProperty, $null, $o, @($v)) }                                   # set a property
function Msg($e) { if ($e.Exception.InnerException) { $e.Exception.InnerException.Message } else { $e.Exception.Message } }

try { $sw = [Runtime.InteropServices.Marshal]::GetActiveObject('SldWorks.Application') }
catch { Fail 'SOLIDWORKS is not running (or is not reachable from this user session). Open SOLIDWORKS and the part, then retry.' }
try { $doc = C $sw 'ActiveDoc' } catch { Fail "Could not talk to SOLIDWORKS: $(Msg $_)" }
if (-not $doc) { Fail 'No document is open in SOLIDWORKS. Open the part you want, then retry.' }
# ponytail: parts only (no assemblies/drawings); an assembly would need a per-component export and mate-aware dimension names.
if ((C $doc 'GetType') -ne 1) { Fail 'The active document is not a part (assemblies and drawings are not supported). Open a single part and retry.' }
if ($Document) {   # the caller means this one part (its path, or its title while it was never saved): never act on another one the user switched to
    $front = C $doc 'GetPathName'; if (-not $front) { $front = C $doc 'GetTitle' }
    if ($front -ne $Document) { Fail "The part in front in SOLIDWORKS is '$(Split-Path $front -Leaf)', not '$(Split-Path $Document -Leaf)'. Open that part or switch to its window, then retry." }
}
Lap 'attach'

$lenUnits = 'mm', 'cm', 'm', 'in', 'ft', 'ft-in'
# type 3 = angular, 16 = angular ordinate: SystemValue is radians; everything else metres
function IsAngle($t) { $t -eq 3 -or $t -eq 16 }
function ToUser($v, $t) { if (IsAngle $t) { [math]::Round($v * 180 / [math]::PI, 6) } else { [math]::Round($v * 1000, 6) } }

# all features, with sub-features (sketches live under their parent feature)
function Get-Features {
    $out = New-Object Collections.ArrayList
    $f = C $doc 'FirstFeature'
    while ($f) {
        [void]$out.Add($f)
        $s = C $f 'GetFirstSubFeature'
        while ($s) { [void]$out.Add($s); $s = C $s 'GetNextSubFeature' }
        $f = C $f 'GetNextFeature'
    }
    $out
}

function Get-Errors {
    foreach ($f in Get-Features) { try { $ec = C $f 'GetErrorCode'; if ($ec -ne 0) { "$(C $f 'Name') (error $ec)" } } catch { } }
}

function Get-Dims {
    $dims = @(); $seen = @{}
    foreach ($f in Get-Features) {
        $dd = C $f 'GetFirstDisplayDimension'
        while ($dd) {
            $d = C $dd 'GetDimension2' @(0)
            if ($d) {
                # FullName is D1@Sketch1@part.Part; Parameter() wants D1@Sketch1. A feature also lists its child sketches' dimensions, so de-duplicate by name.
                $name = ((C $d 'FullName') -split '@')[0..1] -join '@'
                if (-not $seen[$name]) {
                    $seen[$name] = 1
                    $type = C $dd 'Type2'
                    $kind = if (IsAngle $type) { 'deg' } elseif ($type -eq 13) { 'count' } else { 'mm' }   # 13 = scalar (e.g. pattern instance count)
                    $v = C $d 'SystemValue'
                    $dims += [ordered]@{
                        name = $name; feature = $name.Substring($name.IndexOf('@') + 1)
                        value = $(if ($kind -eq 'count') { $v } else { ToUser $v $type }); unit = $kind
                        driven = ((C $d 'DrivenState') -eq 1); _type = $type
                    }
                }
            }
            $dd = C $f 'GetNextDisplayDimension' @($dd)
        }
    }
    $dims
}

# what tells two shapes apart when a hole moved and the volume stayed: the centre of mass (mm) and the principal moments of inertia per mass (mm2), as SOLIDWORKS has them
function Shape($mp) {
    $m = C $mp 'Mass'; $c = C $mp 'CenterOfMass'; $i = C $mp 'PrincipleMomentsOfInertia'
    [ordered]@{ volume_mm3 = [math]::Round((C $mp 'Volume') * 1e9, 3); center_mm = @($c | % { [math]::Round($_ * 1000, 5) }); inertia_mm2 = $(if ($m -gt 0) { @($i | % { [math]::Round($_ / $m * 1e6, 4) }) } else { $null }) }
}

switch ($Action) {
    'info' {
        $o = [ordered]@{ name = (C $doc 'GetTitle'); path = (C $doc 'GetPathName'); saved = (-not (C $doc 'GetSaveFlag')) }
        try { $o.units = $lenUnits[(C $doc 'GetUserPreferenceIntegerValue' @(47))] } catch { }
        try { $o.config = C (C (C $doc 'ConfigurationManager') 'ActiveConfiguration') 'Name' } catch { }
        try { $o.material = C $doc 'GetMaterialPropertyName' @('') } catch { }
        try { $mp = C (C $doc 'Extension') 'CreateMassProperty'; $o.mass_kg = [math]::Round((C $mp 'Mass'), 6); $o.volume_mm3 = [math]::Round((C $mp 'Volume') * 1e9, 3); $o.shape = Shape $mp } catch { }
        try {
            $b = C $doc 'GetPartBox' @($true)   # xmin ymin zmin xmax ymax zmax, metres
            $o.bbox_mm = [ordered]@{ min = @(0..2 | % { [math]::Round($b[$_] * 1000, 3) }); max = @(3..5 | % { [math]::Round($b[$_] * 1000, 3) }) }
        } catch { }
        Out-Json $o
    }
    'export' {
        if (-not $Path) { Fail 'internal: no output path' }
        [void](C $doc 'ClearSelection2' @($true))   # with a body, face or feature selected, SOLIDWORKS writes only that body
        # STEP AP214 for this export only, then put the user's preference back. swStepAP = 75.
        $old = $null; try { $old = C $sw 'GetUserPreferenceIntegerValue' @(75); [void](C $sw 'SetUserPreferenceIntegerValue' @(75, 214)) } catch { }
        try {
            # SaveAs3 options: 1 silent + 2 copy. Exporting to STEP never changes the document's own path or saves the SLDPRT.
            $err = C $doc 'SaveAs3' @($Path, 0, 3)
        } finally { if ($null -ne $old) { try { [void](C $sw 'SetUserPreferenceIntegerValue' @(75, $old)) } catch { } } }
        Lap 'save_step'
        if (-not (Test-Path -LiteralPath $Path)) { Fail "SOLIDWORKS did not write the STEP file (SaveAs3 error code $err)." }
        $shape = $null; try { $shape = Shape (C (C $doc 'Extension') 'CreateMassProperty') } catch { }
        Out-Json ([ordered]@{ name = (C $doc 'GetTitle'); path = (C $doc 'GetPathName'); step = $Path; bytes = (Get-Item -LiteralPath $Path).Length; shape = $shape; ms = $ms })
    }
    'list' {
        $all = Get-Dims
        $o = [ordered]@{ part = (C $doc 'GetTitle'); total = @($all).Count }
        $o.dimensions = @($all | Select-Object -First 200 | % { $_.Remove('_type'); $_ })
        if ($o.total -gt 200) { $o.note = "Showing the first 200 of $($o.total) dimensions." }
        try {
            $em = C $doc 'GetEquationMgr'; $eq = @()
            for ($i = 0; $i -lt (C $em 'GetCount'); $i++) { $eq += (C $em 'Equation' @($i)) }
            if ($eq) { $o.equations = $eq }   # global variables and equations, as written in SOLIDWORKS
        } catch { }
        Out-Json $o
    }
    'set' {
        $p = $null; try { $p = C $doc 'Parameter' @($Name) } catch { }
        if (-not $p) { Fail "No dimension named '$Name'. Call list_dimensions and use a name exactly as listed (like D1@Sketch1)." }
        $dim = $null; foreach ($x in Get-Dims) { if ($x.name -eq $Name) { $dim = $x; break } }
        $type = if ($dim) { $dim._type } else { 2 }
        Lap 'find_dim'
        if ((C $p 'DrivenState') -eq 1) { Fail "'$Name' is a driven (reference) dimension: it is calculated, not set. Change the dimension that drives it." }
        if ($type -ne 16 -and -not (IsAngle $type) -and $Value -le 0) { Fail "Lengths must be greater than 0 mm (got $Value)." }
        $was = Get-Errors
        $old = if ($type -eq 13) { C $p 'SystemValue' } else { ToUser (C $p 'SystemValue') $type }
        S $p 'SystemValue' $(if (IsAngle $type) { $Value * [math]::PI / 180 } elseif ($type -eq 13) { $Value } else { $Value / 1000 })
        $ok = C $doc 'EditRebuild3'
        Lap 'rebuild'
        $bad = Get-Errors
        Lap 'error_scan'
        Out-Json ([ordered]@{
            name = $Name; old = $old; new = $(if ($type -eq 13) { C $p 'SystemValue' } else { ToUser (C $p 'SystemValue') $type }); unit = $(if (IsAngle $type) { 'deg' } elseif ($type -eq 13) { 'count' } else { 'mm' })
            rebuilt = [bool]$ok; rebuild_errors = @($bad); errors_before = @($was); ms = $ms
            saved = $false; note = 'The change is NOT saved: the file on disk is unchanged. Save in SOLIDWORKS to keep it, or close without saving to discard.'
        })
    }
    default { Fail "internal: unknown action '$Action'" }
}
