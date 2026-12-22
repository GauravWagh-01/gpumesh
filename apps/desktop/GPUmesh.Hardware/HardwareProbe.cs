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

    private readonly Func<string?> _gpuCsvProvider;

    public SystemHardwareProbe(Func<string?>? gpuCsvProvider = null)
    {
        _gpuCsvProvider = gpuCsvProvider ?? TryQueryNvidiaSmi;
    }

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
