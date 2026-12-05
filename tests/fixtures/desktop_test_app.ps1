# A small Windows Forms app for the desktop-agent tests (its own process, nothing real is touched).
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$form = New-Object System.Windows.Forms.Form
$form.Text = "NewGen Test App"
$form.Size = New-Object System.Drawing.Size(460, 360)
$form.StartPosition = "CenterScreen"
$form.TopMost = $true

function Add-Control($control, $x, $y, $w) {
    $control.Location = New-Object System.Drawing.Point($x, $y)
    if ($w) { $control.Width = $w }
    $form.Controls.Add($control)
    return $control
}

$label = Add-Control (New-Object System.Windows.Forms.Label) 20 20 300
$label.Text = "Your name"
$name = Add-Control (New-Object System.Windows.Forms.TextBox) 20 45 300
$name.AccessibleName = "Your name"
$pwLabel = Add-Control (New-Object System.Windows.Forms.Label) 20 80 300
$pwLabel.Text = "Password"
$password = Add-Control (New-Object System.Windows.Forms.TextBox) 20 105 300
$password.AccessibleName = "Password"
$password.UseSystemPasswordChar = $true
$subscribe = Add-Control (New-Object System.Windows.Forms.CheckBox) 20 140 300
$subscribe.Text = "Subscribe to news"
$greeting = Add-Control (New-Object System.Windows.Forms.Label) 20 250 400
$greeting.Text = "No greeting yet"

$show = Add-Control (New-Object System.Windows.Forms.Button) 20 175 130
$show.Text = "Show greeting"
$show.Add_Click({ $greeting.Text = "Hello, " + $name.Text + "!" })

$dialogButton = Add-Control (New-Object System.Windows.Forms.Button) 160 175 130
$dialogButton.Text = "Open dialog"
$dialogButton.Add_Click({
    $dialog = New-Object System.Windows.Forms.Form
    $dialog.Text = "Test Dialog"
    $dialog.Size = New-Object System.Drawing.Size(260, 140)
    $dialog.StartPosition = "CenterParent"
    $dialog.TopMost = $true
    $close = New-Object System.Windows.Forms.Button
    $close.Text = "Close dialog"
    $close.Location = New-Object System.Drawing.Point(60, 40)
    $close.Width = 120
    $close.Add_Click({ $dialog.Close() })
    $dialog.Controls.Add($close)
    [void]$dialog.ShowDialog($form)
})

$delete = Add-Control (New-Object System.Windows.Forms.Button) 300 175 130
$delete.Text = "Delete everything"
$delete.Add_Click({ $greeting.Text = "Deleted!" })

[void]$form.ShowDialog()
