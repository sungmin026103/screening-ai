; SR Studio Windows 설치 프로그램 (NSIS, zlib 라이선스). 관리자 권한 없이 현재 사용자에게만 설치한다.
; build.ps1이 부른다: makensis /INPUTCHARSET UTF8 /DVERSION=.. /DSTAGE=.. /DOUT=.. installer.nsi
Unicode true
SetCompressor /SOLID lzma
!include "MUI2.nsh"

!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\SRStudio"
!define PYW "$INSTDIR\python\pythonw.exe"
!define LAUNCH "$INSTDIR\app\windows\launcher.py"

Name "SR Studio"
OutFile "${OUT}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\SR Studio"
BrandingText "SR Studio ${VERSION}"

!define MUI_ICON "${STAGE}\app\windows\srstudio.ico"
!define MUI_UNICON "${STAGE}\app\windows\srstudio.ico"
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION RunApp
!define MUI_FINISHPAGE_RUN_TEXT "SR Studio 실행"
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Korean"

Function RunApp
  Exec '"${PYW}" "${LAUNCH}"'
FunctionEnd

!macro StopAndClear
  IfFileExists "${PYW}" 0 +2
    ExecWait '"${PYW}" "${LAUNCH}" --stop'
  ; 우리가 만든 하위 폴더만 지운다
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\app_new"
  RMDir /r "$INSTDIR\app_old"
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\tesseract"
!macroend

Section
  !insertmacro StopAndClear
  SetOutPath "$INSTDIR"
  File /r "${STAGE}\*.*"
  SetOutPath "$INSTDIR\app"
  CreateShortcut "$DESKTOP\SR Studio.lnk" "${PYW}" '"${LAUNCH}"' "$INSTDIR\app\windows\srstudio.ico"
  CreateShortcut "$SMPROGRAMS\SR Studio.lnk" "${PYW}" '"${LAUNCH}"' "$INSTDIR\app\windows\srstudio.ico"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  WriteRegStr HKCU "${UNINST}" "DisplayName" "SR Studio"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\app\windows\srstudio.ico"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  SetOutPath "$TEMP"
  !insertmacro StopAndClear
  Delete "$DESKTOP\SR Studio.lnk"
  Delete "$SMPROGRAMS\SR Studio.lnk"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINST}"
  ; 사용자 폴더의 "SR Studio"(프로젝트 데이터)는 지우지 않는다
SectionEnd
