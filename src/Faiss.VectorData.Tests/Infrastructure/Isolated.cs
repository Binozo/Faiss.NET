using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Faiss.VectorData.Tests.Infrastructure;

internal static class Isolated
{
    private const string ChildVariable = "FAISS_ISOLATED_TEST";
    private static readonly TimeSpan Timeout = TimeSpan.FromMinutes(10);

    public static async Task RunAsync(object testClass, Func<Task> scenario, [CallerMemberName] string testMethod = "")
    {
        if (Environment.GetEnvironmentVariable(ChildVariable) is not null)
        {
            await scenario();
            return;
        }

        string executable = Path.Combine(AppContext.BaseDirectory, typeof(Isolated).Assembly.GetName().Name + (OperatingSystem.IsWindows() ? ".exe" : ""));
        var start = new ProcessStartInfo(executable, ["-method", $"{testClass.GetType().FullName}.{testMethod}", "-noColor", "-noLogo"])
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            Environment =
            {
                [ChildVariable] = "1",
                // glibc raises this limit on its own and then keeps freed memory for later, which would hide leaks
                ["MALLOC_MMAP_THRESHOLD_"] = "131072",
            },
        };

        using var process = Process.Start(start)!;
        Task<string> output = process.StandardOutput.ReadToEndAsync();
        Task<string> error = process.StandardError.ReadToEndAsync();

        using var timeout = new CancellationTokenSource(Timeout);
        try
        {
            await process.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            process.Kill(entireProcessTree: true);
            Assert.Fail($"The test process did not finish within {Timeout}, it is either deadlocked or far too slow.\n{await output}{await error}");
        }

        string log = await output + await error;

        // 0 = passed, 1 = failed, everything else means that the process died
        Assert.True(process.ExitCode is 0 or 1, $"The test process crashed with exit code {process.ExitCode}.\n{log}");
        Assert.True(process.ExitCode == 0, log);

        // Protects against a filter that matches nothing, which would make the test pass without running it
        Assert.DoesNotContain("Total: 0", log);
    }
}
