using System.Collections.Concurrent;
using System.Diagnostics.Tracing;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Faiss.Tests.Infrastructure;
using Xunit;

[assembly: AssemblyFixture(typeof(HandleLeakDetector))]

namespace Faiss.Tests.Infrastructure;

/// <summary>
/// Records every owning faiss handle that the garbage collector had to clean up because nobody disposed it.
/// </summary>
public sealed class HandleLeakDetector : EventListener
{
    private const EventKeywords GarbageCollection = (EventKeywords)0x1;

    private readonly ConcurrentDictionary<Type, int> _forgotten = new();
    private readonly ManualResetEventSlim _markerSeen = new();
    private volatile bool _isPaused;

    protected override void OnEventSourceCreated(EventSource eventSource)
    {
        if (eventSource.Name == "Microsoft-Windows-DotNETRuntime")
            EnableEvents(eventSource, EventLevel.Verbose, GarbageCollection);
    }

    protected override void OnEventWritten(EventWrittenEventArgs eventData)
    {
        if (eventData.EventName != "FinalizeObject")
            return;

        var type = Type.GetTypeFromHandle(RuntimeTypeHandle.FromIntPtr((IntPtr)eventData.Payload![0]!))!;

        if (type == typeof(Marker))
            _markerSeen.Set();
        else if (!_isPaused && IsOwningFaissHandle(type))
            _forgotten.AddOrUpdate(type, 1, (_, count) => count + 1);
    }

    // Borrowed handles do not own any native memory
    private static bool IsOwningFaissHandle(Type type)
        => type.IsSubclassOf(typeof(SafeHandle))
        && type.FullName!.StartsWith("Faiss.", StringComparison.Ordinal)
        && !type.Name.Contains("Borrowed", StringComparison.Ordinal);

    public void AssertNothingForgotten()
    {
        WaitForPendingEvents();
        Assert.True(_forgotten.IsEmpty, "Never disposed:\n" + string.Join("\n", _forgotten.OrderByDescending(f => f.Value).Select(f => $"{f.Value} x {f.Key}")));
    }

    /// <summary>Handles that were already forgotten when this is called still count for the previous state.</summary>
    public void SetPaused(bool isPaused)
    {
        WaitForPendingEvents();
        _isPaused = isPaused;
    }

    /// <summary>The runtime reports finalized objects with a delay, but in order. Once the marker arrives, everything before it did too.</summary>
    private void WaitForPendingEvents()
    {
        // Finalizing an object can make others unreachable
        Collect();
        Collect();

        _markerSeen.Reset();
        CreateMarker();
        Collect();
        Assert.True(_markerSeen.Wait(TimeSpan.FromSeconds(30)), "The runtime does not report finalized objects, so forgotten handles cannot be detected.");
    }

    private static void Collect()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }

    // Must not be inlined, otherwise the marker could stay reachable
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CreateMarker() => _ = new Marker();

    private sealed class Marker
    {
        ~Marker()
        {
        }
    }
}
