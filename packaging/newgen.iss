; Inno Setup 6 script for NewGen.
; Compiled by packaging\build.ps1:  ISCC.exe /DAppVersion=0.1.0 packaging\newgen.iss
; Input:  dist\NewGen\   (PyInstaller one-folder build)
; Output: dist\NewGen-Setup-<version>.exe

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

#define AppName "NewGen"
#define AppExe "NewGen.exe"
#define AppPublisher "NewGen"

[Setup]
; Fixed AppId: keep it the same forever so upgrades replace the existing install.
AppId={{6F3B2A9E-4C1D-4E8B-9A57-2D9C8E1F7B34}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
VersionInfoVersion={#AppVersion}
; Per-user install: no admin prompt, installs under %LOCALAPPDATA%\Programs\NewGen.
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=NewGen-Setup-{#AppVersion}
SetupIconFile=newgen.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
; Close a running NewGen before upgrading/uninstalling.
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Upgrades: clear the old program files first so stale libraries from a previous build never linger.
; (Only {app} - never the user's data folder.)
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\NewGen\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{autoprograms}\{#AppName} setup"; Filename: "{app}\{#AppExe}"; Parameters: "--setup"; WorkingDir: "{app}"; Comment: "Change local/cloud mode, provider and API keys"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Remove anything created at runtime inside the program files. Deliberately limited to {app}\_internal
; (never "{app}" itself, in case someone installed into a folder that also holds other files).
Type: filesandordirs; Name: "{app}\_internal"

; NOTE: the uninstaller intentionally does NOT touch %USERPROFILE%\.newgen.
; That folder holds the user's downloaded AI models (several GB), llama-server, settings,
; memories and conversation history. Uninstalling (or upgrading by uninstall + reinstall)
; must not throw those away; users who want a clean slate can delete the folder by hand.
; API keys stored in Windows Credential Manager are likewise left alone.
