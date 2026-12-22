# GPUmesh.App.WinUI

Unpackaged **WinUI 3** desktop executable for GPUmesh (`v1.2-frozen`), hosting the Prompt Workspace, Cluster Monitor, and Settings & Local Worker Agent tabs.

- **Target framework:** `net10.0-windows10.0.19041.0` (`win-x64`, unpackaged `WindowsPackageType=None`)
- **Packages (pinned to local offline cache):**
  - `Microsoft.WindowsAppSDK` `2.7.2`
  - `Microsoft.Windows.SDK.BuildTools` `10.0.26100.4654`
- **Architecture note (ADR-013):** The desktop client performs **no** client-side tokenization, chat-template formatting, or detokenization. Raw prompts are sent verbatim to the Coordinator over REST and already-detokenized UTF-8 chunks are streamed over WebSocket.
- **Settings file:** `%LOCALAPPDATA%\GPUmesh\settings.json` (managed via `JsonFileSettingsStore`).

## Build (Offline)

```powershell
dotnet restore apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --source "$env:USERPROFILE\.nuget\packages"
dotnet build apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --no-restore -c Debug
```

## Run

```powershell
dotnet run --project apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --no-build --no-restore
```

> Requires the .NET 10 Windows runtime and the Windows App SDK 2.7 runtime installed on the target machine (`SelfContained=false`, `WindowsAppSDKSelfContained=false`).
