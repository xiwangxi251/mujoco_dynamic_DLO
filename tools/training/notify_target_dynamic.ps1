param([string]$Title,[string]$Message,[string]$AppId)
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument,Windows.Data.Xml.Dom.XmlDocument,ContentType=WindowsRuntime] | Out-Null
$document = New-Object Windows.Data.Xml.Dom.XmlDocument
$titleText = [System.Security.SecurityElement]::Escape($Title)
$messageText = [System.Security.SecurityElement]::Escape($Message)
$document.LoadXml("<toast><visual><binding template='ToastGeneric'><text>$titleText</text><text>$messageText</text></binding></visual></toast>")
$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($AppId)
if ($null -ne $notifier.Setting -and $notifier.Setting.ToString() -ne 'Enabled') { throw "Notifications are $($notifier.Setting)" }
$toast = [Windows.UI.Notifications.ToastNotification]::new($document)
$notifier.Show($toast)
Write-Output '{"submitted":true}'
