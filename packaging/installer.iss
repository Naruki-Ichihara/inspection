; Inno Setup script of the inspection viewer. Run through build.py, which passes
; AppVersion, Dist (PyInstaller output and staged components), Output and Root.
;
; The app (dist\inspection) is always installed. Each plugin is a component, all selected
; by default; FE mesh (gmsh, GPL) sits under UD fibre tracking, which it needs. Running
; the installer again with a component left out removes it.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Dist
  #define Dist "dist"
#endif
#ifndef Output
  #define Output "output"
#endif
#ifndef Root
  #define Root ".."
#endif

#define Plugins "{app}\_internal\inspection\plugin"

[Setup]
AppId={{920FA44D-198D-427E-A014-91D3A19D5EB1}
AppName=inspection
AppVersion={#AppVersion}
AppVerName=inspection {#AppVersion}
AppPublisher=Naruki Ichihara
AppPublisherURL=https://github.com/Naruki-Ichihara/inspection
DefaultDirName={localappdata}\Programs\inspection
DefaultGroupName=inspection
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#Output}
OutputBaseFilename=inspection-setup-{#AppVersion}
SetupIconFile={#Dist}\..\build\inspection.ico
UninstallDisplayIcon={app}\inspection.exe
LicenseFile={#Root}\LICENSE
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
CloseApplications=yes

[Types]
Name: "full"; Description: "Viewer and every plugin"
Name: "viewer"; Description: "Viewer only"
Name: "custom"; Description: "Choose the plugins"; Flags: iscustom

[Components]
Name: "app"; Description: "Viewer (regions, orientation, Otsu, reading and writing)"; Types: full viewer custom; Flags: fixed
Name: "composites"; Description: "Composites: materials, elastic properties, compressive and bending strength"; Types: full
Name: "insegt"; Description: "InSegt: interactive segmentation from a few annotated slices"; Types: full
Name: "ud_fibres"; Description: "UD fibre tracking: continuous fibres along z, reconstruction"; Types: full; Flags: checkablealone
Name: "ud_fibres\mesh"; Description: "FE mesh: tetrahedral meshes of the fibres (includes gmsh, GPL)"; Types: full

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Dist}\inspection\*"; DestDir: "{app}"; Components: app; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Dist}\components\composites\*"; DestDir: "{app}\_internal"; Components: composites; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Dist}\components\insegt\*"; DestDir: "{app}\_internal"; Components: insegt; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Dist}\components\ud_fibres\*"; DestDir: "{app}\_internal"; Components: ud_fibres; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Dist}\components\mesh\*"; DestDir: "{app}\_internal"; Components: ud_fibres\mesh; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; a plugin left out when installing again: remove what an earlier install put there
Type: filesandordirs; Name: "{#Plugins}\composites"; Components: not composites
Type: filesandordirs; Name: "{#Plugins}\insegt"; Components: not insegt
Type: filesandordirs; Name: "{#Plugins}\ud_fiber_track"; Components: not ud_fibres
Type: files; Name: "{app}\_internal\gmsh.py"; Components: not ud_fibres\mesh
Type: files; Name: "{app}\_internal\gmsh-*.dll"; Components: not ud_fibres\mesh
Type: files; Name: "{app}\_internal\gmsh-NOTICE.txt"; Components: not ud_fibres\mesh
Type: filesandordirs; Name: "{app}\_internal\__pycache__"
; byte code of an older version
Type: filesandordirs; Name: "{app}\_internal\inspection"

[UninstallDelete]
; byte code Python wrote next to the sources
Type: filesandordirs; Name: "{app}\_internal\inspection"
Type: filesandordirs; Name: "{app}\_internal\__pycache__"

[Icons]
Name: "{group}\inspection"; Filename: "{app}\inspection.exe"
Name: "{group}\Uninstall inspection"; Filename: "{uninstallexe}"
Name: "{autodesktop}\inspection"; Filename: "{app}\inspection.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\inspection.exe"; Description: "{cm:LaunchProgram,inspection}"; Flags: nowait postinstall skipifsilent
