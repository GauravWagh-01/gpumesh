namespace GPUmesh.Hardware;

/// <summary>
/// Snapshot of a single GPU device reported by the host hardware probe.
/// </summary>
public sealed record GpuDeviceInfo(
    string Name,
    ulong TotalVramBytes,
    ulong FreeVramBytes,
    double UtilizationPercent,
    string DriverVersion);

/// <summary>
/// Snapshot of host CPU, system memory, and discovered GPU devices.
/// </summary>
public sealed record HostHardwareSnapshot(
    string Hostname,
    string OsDescription,
    int CpuCores,
    ulong TotalRamBytes,
    ulong AvailableRamBytes,
    IReadOnlyList<GpuDeviceInfo> Gpus);

/// <summary>
/// Selectable compute device option exposed in the Desktop GPU picker UI.
/// </summary>
public sealed record GpuSelectionOption(
    string Id,
    string DisplayName,
    string Description,
    string Backend,
    int MainGpuIndex,
    int GpuLayers,
    bool IsDiscrete);
