using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;

namespace GPUmesh.Hardware;

/// <summary>
/// Pure parser for <c>nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader,nounits</c>.
/// </summary>
public static class NvidiaSmiParser
{
    private const ulong BytesPerMebibyte = 1024UL * 1024UL;
    private const int ExpectedColumnCount = 5;

    public static IReadOnlyList<GpuDeviceInfo> ParseCsv(string output)
    {
        if (string.IsNullOrWhiteSpace(output))
        {
            return [];
        }

        var devices = new List<GpuDeviceInfo>();
        var lines = output.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);

        foreach (var rawLine in lines)
        {
            var line = rawLine.Trim();
            if (line.Length == 0)
            {
                continue;
            }

            var columns = line.Split(',');
            if (columns.Length != ExpectedColumnCount)
            {
                continue;
            }

            var name = columns[0].Trim();
            var totalRaw = columns[1].Trim();
            var freeRaw = columns[2].Trim();
            var utilRaw = columns[3].Trim();
            var driverVersion = columns[4].Trim();

            if (name.Length == 0 || driverVersion.Length == 0)
            {
                continue;
            }

            if (!TryParseMiBToBytes(totalRaw, out var totalVramBytes) ||
                !TryParseMiBToBytes(freeRaw, out var freeVramBytes))
            {
                continue;
            }

            if (!double.TryParse(utilRaw, NumberStyles.Float, CultureInfo.InvariantCulture, out var utilizationPercent) ||
                !double.IsFinite(utilizationPercent) ||
                utilizationPercent < 0.0 ||
                utilizationPercent > 100.0)
            {
                continue;
            }

            devices.Add(new GpuDeviceInfo(
                Name: name,
                TotalVramBytes: totalVramBytes,
                FreeVramBytes: freeVramBytes,
                UtilizationPercent: utilizationPercent,
                DriverVersion: driverVersion));
        }

        return devices;
    }

    private static bool TryParseMiBToBytes(string raw, out ulong bytes)
    {
        if (ulong.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out var wholeMiB))
        {
            if (wholeMiB > ulong.MaxValue / BytesPerMebibyte)
            {
                bytes = 0;
                return false;
            }

            bytes = wholeMiB * BytesPerMebibyte;
            return true;
        }

        if (double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out var fractionalMiB) &&
            double.IsFinite(fractionalMiB) &&
            fractionalMiB >= 0.0)
        {
            var scaled = Math.Round(fractionalMiB * BytesPerMebibyte);
            if (scaled > ulong.MaxValue)
            {
                bytes = 0;
                return false;
            }

            bytes = (ulong)scaled;
            return true;
        }

        bytes = 0;
        return false;
    }
}

/// <summary>
/// Captures host hardware capabilities and utilization snapshots.
/// </summary>
public interface IHardwareProbe
{
    HostHardwareSnapshot CaptureSnapshot();
}

/// <summary>
/// Pure-BCL hardware probe collecting live CPU/RAM metrics with a pluggable GPU CSV provider.
/// </summary>
public sealed class SystemHardwareProbe : IHardwareProbe
{
    private const string NvidiaSmiArguments =
        "--query-gpu=name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader,nounits";
    private static readonly TimeSpan NvidiaSmiTimeout = TimeSpan.FromSeconds(3);
    private static readonly TimeSpan VulkanInfoTimeout = TimeSpan.FromSeconds(4);

    private readonly Func<string?> _gpuCsvProvider;
    private readonly Func<string?>? _vulkanSummaryProvider;

    public SystemHardwareProbe(
        Func<string?>? gpuCsvProvider = null,
        Func<string?>? vulkanSummaryProvider = null)
    {
        _gpuCsvProvider = gpuCsvProvider ?? TryQueryNvidiaSmi;
        _vulkanSummaryProvider = vulkanSummaryProvider;
    }

    /// <summary>
    /// Discovers selectable compute devices for the GPU picker (Auto, every Vulkan/NVIDIA GPU, and CPU Only).
    /// </summary>
    public IReadOnlyList<GpuSelectionOption> DiscoverSelectableGpus()
    {
        var options = new List<GpuSelectionOption>();
        var nvidiaGpus = SafeParseNvidiaSmi();
        var vulkanSummary = SafeQueryVulkanSummary();
        var vulkanDevices = VulkanDeviceParser.ParseSummary(vulkanSummary);

        GpuSelectionOption? bestDiscrete = null;

        if (vulkanDevices.Count > 0)
        {
            foreach (var dev in vulkanDevices)
            {
                var matchedNvidia = nvidiaGpus.FirstOrDefault(g =>
                    dev.Name.Contains(g.Name, StringComparison.OrdinalIgnoreCase) ||
                    g.Name.Contains(dev.Name, StringComparison.OrdinalIgnoreCase));

                var kindLabel = dev.IsDiscrete ? "Discrete GPU" : "Integrated GPU";
                var vramText = matchedNvidia is not null && matchedNvidia.TotalVramBytes > 0
                    ? $" · {FormatBytesGb(matchedNvidia.TotalVramBytes)} VRAM"
                    : string.Empty;
                var display = $"GPU {dev.Index}: {dev.Name} ({(dev.IsDiscrete ? "Discrete" : "Integrated")})";
                var desc = $"{kindLabel}{vramText} · Index {dev.Index}";

                var option = new GpuSelectionOption(
                    Id: $"gpu:{dev.Index}",
                    DisplayName: display,
                    Description: desc,
                    Backend: matchedNvidia is not null ? "auto" : "vulkan",
                    MainGpuIndex: dev.Index,
                    GpuLayers: -1,
                    IsDiscrete: dev.IsDiscrete);
                options.Add(option);

                if (dev.IsDiscrete && bestDiscrete is null)
                {
                    bestDiscrete = option;
                }
            }
        }
        else if (nvidiaGpus.Count > 0)
        {
            for (var i = 0; i < nvidiaGpus.Count; i++)
            {
                var g = nvidiaGpus[i];
                var vramText = g.TotalVramBytes > 0 ? $" · {FormatBytesGb(g.TotalVramBytes)} VRAM" : string.Empty;
                var option = new GpuSelectionOption(
                    Id: $"gpu:{i}",
                    DisplayName: $"GPU {i}: {g.Name} (Discrete)",
                    Description: $"Discrete NVIDIA GPU{vramText} · Driver {g.DriverVersion}",
                    Backend: "auto",
                    MainGpuIndex: i,
                    GpuLayers: -1,
                    IsDiscrete: true);
                options.Add(option);
                bestDiscrete ??= option;
            }
        }

        var autoOption = new GpuSelectionOption(
            Id: "auto",
            DisplayName: bestDiscrete is not null
                ? $"Auto ({bestDiscrete.DisplayName.Split(':')[1].Split('(')[0].Trim()})"
                : "Auto (Prefer Discrete GPU)",
            Description: bestDiscrete is not null
                ? $"Automatically prefers {bestDiscrete.DisplayName} when GPU offload is enabled."
                : "Automatically picks the best available GPU backend (falls back to CPU).",
            Backend: "auto",
            MainGpuIndex: bestDiscrete?.MainGpuIndex ?? -1,
            GpuLayers: -1,
            IsDiscrete: bestDiscrete is not null);

        var cpuOption = new GpuSelectionOption(
            Id: "cpu",
            DisplayName: "CPU Only",
            Description: "Runs all model layers on system CPU threads (no GPU offload).",
            Backend: "cpu",
            MainGpuIndex: -1,
            GpuLayers: 0,
            IsDiscrete: false);

        var result = new List<GpuSelectionOption>(options.Count + 2) { autoOption };
        result.AddRange(options);
        result.Add(cpuOption);
        return result;
    }

    private IReadOnlyList<GpuDeviceInfo> SafeParseNvidiaSmi()
    {
        try
        {
            var csv = _gpuCsvProvider();
            return string.IsNullOrWhiteSpace(csv) ? [] : NvidiaSmiParser.ParseCsv(csv);
        }
        catch (Exception ex) when (ex is Win32Exception or IOException or InvalidOperationException or TimeoutException)
        {
            return [];
        }
    }

    private string? SafeQueryVulkanSummary()
    {
        try
        {
            return (_vulkanSummaryProvider ?? TryQueryVulkanInfo)();
        }
        catch (Exception ex) when (ex is Win32Exception or IOException or InvalidOperationException or TimeoutException)
        {
            return null;
        }
    }

    private static string FormatBytesGb(ulong bytes) =>
        string.Create(CultureInfo.InvariantCulture, $"{bytes / (1024.0 * 1024.0 * 1024.0):0.0} GB");

    public HostHardwareSnapshot CaptureSnapshot()
    {
        var memoryInfo = GC.GetGCMemoryInfo();
        var totalRamBytes = memoryInfo.TotalAvailableMemoryBytes > 0
            ? (ulong)memoryInfo.TotalAvailableMemoryBytes
            : 0UL;
        var memoryLoadBytes = memoryInfo.MemoryLoadBytes > 0
            ? (ulong)memoryInfo.MemoryLoadBytes
            : 0UL;
        var availableRamBytes = totalRamBytes > memoryLoadBytes
            ? totalRamBytes - memoryLoadBytes
            : 0UL;

        IReadOnlyList<GpuDeviceInfo> gpus = [];
        try
        {
            var csv = _gpuCsvProvider();
            if (!string.IsNullOrWhiteSpace(csv))
            {
                gpus = NvidiaSmiParser.ParseCsv(csv);
            }
        }
        catch (Exception ex) when (ex is Win32Exception or IOException or InvalidOperationException or TimeoutException)
        {
            // GPUs are optional on client hosts; report an empty GPU list when probing fails.
            gpus = [];
        }

        return new HostHardwareSnapshot(
            Hostname: Environment.MachineName,
            OsDescription: RuntimeInformation.OSDescription,
            CpuCores: Environment.ProcessorCount,
            TotalRamBytes: totalRamBytes,
            AvailableRamBytes: availableRamBytes,
            Gpus: gpus);
    }

    private static string? TryQueryNvidiaSmi()
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = "nvidia-smi",
            Arguments = NvidiaSmiArguments,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        try
        {
            using var process = Process.Start(startInfo);
            if (process is null)
            {
                return null;
            }

            using var cts = new CancellationTokenSource(NvidiaSmiTimeout);
            var stdoutTask = process.StandardOutput.ReadToEndAsync(cts.Token);
            if (!process.WaitForExit((int)NvidiaSmiTimeout.TotalMilliseconds))
            {
                TryKill(process);
                return null;
            }

            var output = stdoutTask.GetAwaiter().GetResult();
            return process.ExitCode == 0 ? output : null;
        }
        catch (Exception ex) when (ex is Win32Exception or IOException or InvalidOperationException or OperationCanceledException)
        {
            return null;
        }
    }

    private static string? TryQueryVulkanInfo()
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = "vulkaninfo",
            Arguments = "--summary",
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        try
        {
            using var process = Process.Start(startInfo);
            if (process is null)
            {
                return null;
            }

            using var cts = new CancellationTokenSource(VulkanInfoTimeout);
            var stdoutTask = process.StandardOutput.ReadToEndAsync(cts.Token);
            if (!process.WaitForExit((int)VulkanInfoTimeout.TotalMilliseconds))
            {
                TryKill(process);
                return null;
            }

            var output = stdoutTask.GetAwaiter().GetResult();
            return string.IsNullOrWhiteSpace(output) ? null : output;
        }
        catch (Exception ex) when (ex is Win32Exception or IOException or InvalidOperationException or OperationCanceledException)
        {
            return null;
        }
    }

    private static void TryKill(Process process)
    {
        try
        {
            process.Kill(entireProcessTree: true);
        }
        catch (Exception ex) when (ex is Win32Exception or InvalidOperationException)
        {
            // Best-effort cleanup after timeout.
        }
    }
}

/// <summary>
/// Pure parser for <c>vulkaninfo --summary</c> device entries.
/// </summary>
public static class VulkanDeviceParser
{
    public sealed record ParsedVulkanDevice(int Index, string Name, bool IsDiscrete);

    public static IReadOnlyList<ParsedVulkanDevice> ParseSummary(string? output)
    {
        if (string.IsNullOrWhiteSpace(output))
        {
            return [];
        }

        var devices = new List<ParsedVulkanDevice>();
        var currentIndex = -1;
        string? currentName = null;
        var currentDiscrete = false;

        void Flush()
        {
            if (currentIndex >= 0 && !string.IsNullOrWhiteSpace(currentName))
            {
                devices.Add(new ParsedVulkanDevice(currentIndex, currentName.Trim(), currentDiscrete));
            }
            currentIndex = -1;
            currentName = null;
            currentDiscrete = false;
        }

        foreach (var rawLine in output.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries))
        {
            var line = rawLine.Trim();
            if (line.StartsWith("GPU", StringComparison.OrdinalIgnoreCase) && line.EndsWith(':'))
            {
                var numPart = line[3..^1].Trim();
                if (int.TryParse(numPart, NumberStyles.Integer, CultureInfo.InvariantCulture, out var idx))
                {
                    Flush();
                    currentIndex = idx;
                }
                continue;
            }

            if (currentIndex < 0)
            {
                continue;
            }

            if (line.StartsWith("deviceType", StringComparison.OrdinalIgnoreCase))
            {
                currentDiscrete = line.Contains("DISCRETE_GPU", StringComparison.OrdinalIgnoreCase);
            }
            else if (line.StartsWith("deviceName", StringComparison.OrdinalIgnoreCase))
            {
                var eq = line.IndexOf('=');
                if (eq >= 0 && eq + 1 < line.Length)
                {
                    currentName = line[(eq + 1)..].Trim();
                }
            }
        }

        Flush();
        return devices;
    }
}
