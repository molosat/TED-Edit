# Answers the editor's native "Save map as" dialog from outside the editor process: types the
# file path into the file-name box and presses Save. It opens no dialog and saves nothing itself;
# when it fails it closes any dialog it found and exits 1, so the editor is never left blocked.
# A separate process because UI Automation calls from the editor's GUI thread into its own dialog
# risk a deadlock (docs/testing/journeys-spikes.md, "The native Save As dialog").
param(
    [Parameter(Mandatory = $true)] [int] $EditorProcessId,
    [Parameter(Mandatory = $true)] [string] $FilePath,
    [int] $TimeoutSeconds = 30
)

$ErrorActionPreference = 'Stop'

# The common file dialog's window class, and its controls' automation ids (locale-independent).
$DialogClassName = '#32770'
$FileNameBoxAutomationId = '1001'
$SaveButtonAutomationId = '1'
$WM_SETTEXT = 0x000C
$WM_CLOSE = 0x0010
$BM_CLICK = 0x00F5
$PollMilliseconds = 100

function Find-SaveDialog {
    # The dialog is not a child of the desktop root: UI Automation lists it under its owner,
    # one of the editor's top-level windows.
    $automation = [System.Windows.Automation.AutomationElement]
    $editorCondition = New-Object System.Windows.Automation.PropertyCondition($automation::ProcessIdProperty, $EditorProcessId)
    $dialogCondition = New-Object System.Windows.Automation.PropertyCondition($automation::ClassNameProperty, $DialogClassName)
    $children = [System.Windows.Automation.TreeScope]::Children
    foreach ($editorWindow in $automation::RootElement.FindAll($children, $editorCondition)) {
        $dialog = $editorWindow.FindFirst($children, $dialogCondition)
        if ($null -ne $dialog) { return $dialog }
    }
    return $null
}

function Find-Control($dialog, [string] $automationId, $treeScope) {
    $automation = [System.Windows.Automation.AutomationElement]
    $condition = New-Object System.Windows.Automation.PropertyCondition($automation::AutomationIdProperty, $automationId)
    return $dialog.FindFirst($treeScope, $condition)
}

function Close-SaveDialog {
    # Posted, not sent: the editor's thread may be busy, and a failing driver must not wait on it.
    $dialog = Find-SaveDialog
    if ($null -ne $dialog) {
        [void] [TedJourneys.NativeMethods]::PostMessage([IntPtr] $dialog.Current.NativeWindowHandle, $WM_CLOSE, [IntPtr]::Zero, [IntPtr]::Zero)
    }
}

function Save-Through-Dialog {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $dialog = Find-SaveDialog
        if ($null -ne $dialog) {
            $fileNameBox = Find-Control $dialog $FileNameBoxAutomationId ([System.Windows.Automation.TreeScope]::Descendants)
            $saveButton = Find-Control $dialog $SaveButtonAutomationId ([System.Windows.Automation.TreeScope]::Children)
            if ($null -ne $fileNameBox -and $null -ne $saveButton) {
                # The .NET client sees both as panes with no Value or Invoke pattern, so the
                # driver acts on their native window handles.
                $fileNameHandle = [IntPtr] $fileNameBox.Current.NativeWindowHandle
                $saveHandle = [IntPtr] $saveButton.Current.NativeWindowHandle
                [void] [TedJourneys.NativeMethods]::SendMessage($fileNameHandle, $WM_SETTEXT, [IntPtr]::Zero, $FilePath)
                [void] [TedJourneys.NativeMethods]::SendMessage($saveHandle, $BM_CLICK, [IntPtr]::Zero, $null)
                return
            }
        }
        Start-Sleep -Milliseconds $PollMilliseconds
    }
    throw "No usable 'Save map as' dialog of process $EditorProcessId within $TimeoutSeconds s"
}

try {
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    Add-Type -Namespace TedJourneys -Name NativeMethods -MemberDefinition @'
[DllImport("user32.dll", CharSet = CharSet.Unicode)]
public static extern IntPtr SendMessage(IntPtr window, uint message, IntPtr wParam, string lParam);
[DllImport("user32.dll")]
public static extern bool PostMessage(IntPtr window, uint message, IntPtr wParam, IntPtr lParam);
'@
    Save-Through-Dialog
    exit 0
}
catch {
    [Console]::Error.WriteLine("Save As driver failed: $($_.Exception.Message)")
    try { Close-SaveDialog } catch { [Console]::Error.WriteLine("Could not close the dialog: $($_.Exception.Message)") }
    exit 1
}
