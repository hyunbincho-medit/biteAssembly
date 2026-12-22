; Inno Setup 7 x64. Sources are relative to this file.
#define Product "MEDIT Bite Assembly"
#define Program "MEDITBiteAssembly.exe"
#ifndef ReleaseVersion
  #define ReleaseVersion "1.2.0"
#endif
#define SourceRoot "..\dist\" + ReleaseVersion + "\MEDITBiteAssembly"

[Setup]
; New product name and id: installs beside a v1.1.0 "Bite Alignment" installation.
AppId=MEDITBiteAssembly.Research
AppName={#Product}
AppVersion={#ReleaseVersion}
AppVerName={#Product} {#ReleaseVersion}
VersionInfoVersion={#ReleaseVersion}.0
VersionInfoDescription={#Product} 설치 마법사
VersionInfoProductName={#Product}
OutputDir=..\installer
OutputBaseFilename=MEDITBiteAssembly_Setup_v{#ReleaseVersion}
SetupArchitecture=x64
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\MEDITBiteAssembly
DisableDirPage=no
DisableProgramGroupPage=yes
DisableWelcomePage=no
DisableReadyPage=no
WizardStyle=modern dynamic
ShowLanguageDialog=no
UninstallDisplayName={#Product}
UninstallDisplayIcon={app}\{#Program}
CloseApplications=yes
RestartApplications=no
Compression=lzma2/normal
LZMANumBlockThreads=4
SolidCompression=yes
#ifdef SplitMedia
DiskSpanning=yes
DiskSliceSize=2000000000
#endif

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"

[Messages]
WelcomeLabel1=MEDIT Bite Assembly 설치
WelcomeLabel2=현재 Windows 사용자 계정에 [name/ver]을 설치합니다.%n%n상악과 하악 스캔을 정렬하는 사내 연구용 프로그램입니다. AI 모델과 실행 라이브러리가 포함되어 있어 인터넷 연결이나 별도의 Python 설치가 필요하지 않습니다.%n%n설치 전에 실행 중인 MEDIT Bite Assembly를 종료하세요. 이전 이름(Bite Alignment) 설치본은 그대로 남습니다.
FinishedHeadingLabel=MEDIT Bite Assembly 설치 완료
FinishedLabel=설치를 마쳤습니다. 상악과 하악 스캔을 불러온 뒤 AI 자동 정렬을 실행하세요.%n%n예측된 위치와 보정 결과는 연구용입니다. 원본 스캔과 함께 확인하세요.

[Tasks]
Name: "startmenuicon"; Description: "시작 메뉴에 바로 가기 만들기"; GroupDescription: "바로 가기"
Name: "desktopicon"; Description: "바탕 화면에 바로 가기 만들기"; GroupDescription: "바로 가기"

[Files]
Source: "{#SourceRoot}\{#Program}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceRoot}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceRoot}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs
Source: "{#SourceRoot}\weights\garf_ts.pt"; DestDir: "{app}\weights"; Flags: ignoreversion
Source: "{#SourceRoot}\_internal\*"; DestDir: "{app}\_internal"; Flags: ignoreversion recursesubdirs; Excludes: "__pycache__\*,*.pyc,*.pyo"

[Icons]
Name: "{autoprograms}\{#Product}"; Filename: "{app}\{#Program}"; WorkingDir: "{app}"; Tasks: startmenuicon
Name: "{autodesktop}\{#Product}"; Filename: "{app}\{#Program}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Program}"; WorkingDir: "{app}"; Description: "MEDIT Bite Assembly 실행"; Flags: nowait postinstall skipifsilent

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Destination, InstalledPath: String;
begin
  Result := '';
  Destination := ExpandConstant('{app}');
  if FileExists(AddBackslash(Destination) + '{#Program}') then
  begin
    if not RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\MEDITBiteAssembly.Research_is1',
      'InstallLocation', InstalledPath) or
      (CompareText(AddBackslash(InstalledPath), AddBackslash(Destination)) <> 0) then
      Result := '이 폴더에는 기존 실행 파일이 있습니다. 포터블 버전과 구분할 수 있도록 다른 설치 폴더를 선택하세요.';
  end;
end;
