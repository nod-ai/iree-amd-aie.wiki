# Developer's shell

If you're getting errors/problems about win32 compilation or whatever it's because your developer shell isn't defaulting to x64. You can add `-Arch amd64 -HostArch amd64` to the shortcut or create a new shortcut with this "target"

```
C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe -noe -c "&{Import-Module """C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"""; Enter-VsDevShell 941e2056 -Arch amd64 -HostArch amd64}"
```

**Note** the `941e2056` is specific to your system; you can figure it out by finding the conventional Developer PowerShell shortcut at somewhere like 

```
C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Visual Studio 2022\Visual Studio Tools
```

right click it, `Properties -> Target`.

# Boost

We build Boost from source but if you need to have a system install for some other project (eg XRT) then 

1. Download the Boost installer for 1.75 MSVC 14.2 [here](https://sourceforge.net/projects/boost/files/boost-binaries/1.75.0/)
2. Install to somewhere like `C:\local\boost_1_75_0`
3. Rename `C:\boost_1_75_0\lib64-msvc-14.2` to `C:\boost_1_75_0\lib`
4. Use `-DBOOST_ROOT=C:\boost_1_75_0`
   * If that doesn't work try some of the "hints" [here](https://cmake.org/cmake/help/latest/module/FindBoost.html#hints)

# WDK/SDK

Download the ["Windows Driver Kit"](https://learn.microsoft.com/en-us/windows-hardware/drivers/download-the-wdk#download-icon-for-wdk-step-3-install-wdk).

Make sure you have the matching SDK version (eg `10.0.26100.1`) installed/downloaded.

If you did this and `build.bat` is still complaining about not finding `WindowsKernelDevelopmentModule` (or something like that) then try

```pwsh
# pswh
cd "C:\Program Files (x86)\Windows Kits\10\Vsix\VS2022\10.0.26100.0\amd64"
.\WDK.vsix
```

**and if that complains** and tells you that you should install through the Visual Studio installer then startup Visual Studio installer, click `modify` and then switch to the `Individual components` tab:

![image](https://github.com/user-attachments/assets/8f2b0bac-c79c-4a53-a759-bbffa42f9667)


# Driver signing

Enable "testsigning"

```cmd.exe
:: cmd.exe
bcdedit /set testsigning on
```

Install the driver's test certificate 

```pwsh
# pwsh
cd "C:\Program Files (x86)\Windows Kits\10\bin\10.0.22621.0\x64"
certmgr.exe -add ipukmddrv.cer -r localMachine -s root
```