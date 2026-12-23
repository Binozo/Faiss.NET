using Faiss.Cpu.Selectors;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;

namespace Faiss.Cpu.Search.Parameters;

/// <summary>Per-query options for a single search, optionally restricting it to ids that match an <see cref="IDSelector"/>.</summary>
/// <remarks>
/// <b>Not thread-safe:</b> never use the same instance, including derived types, in several searches at the same time.
/// (Indexes with custom ids temporarily replace the native selector while they search, so sharing an instance that has a selector
/// can crash the process with an access violation. Create one instance per search instead. This is cheap, and the
/// <see cref="IDSelector"/> itself may be shared between them.)
/// </remarks>
public class SearchParameters : IDisposable
{
    internal FaissSearchParametersHandle SafeHandle { get; }
    private readonly IDSelector? _selector;
    
    /// <summary>Optional per-query search parameters. <paramref name="selector"/> restricts kNN to matching ids.</summary>
    /// <param name="selector">
    /// Ids to consider during search, or <see langword="null"/> for no filter.
    /// Must remain undisposed for the lifetime of this instance. Native SearchParameters does not own the selector.
    /// </param>
    /// <remarks>
    /// This object borrows <paramref name="selector"/>. Do not dispose the selector while these parameters are in use.
    /// <c>using var sp = new SearchParameters(IDSelector.Batch(1, 2).Not());</c> is safe: the selector is rooted by this instance.
    /// </remarks>
    public SearchParameters(IDSelector? selector = null) :  this(CreateHandle(selector), selector)
    {
    }

    internal SearchParameters(FaissSearchParametersHandle handle, IDSelector? selector)
    {
        SafeHandle = handle;
        _selector = selector;
    }

    /// <summary>Whether these parameters restrict the search to an <see cref="IDSelector"/>.</summary>
    internal bool HasSelector => _selector is not null;

    private static FaissSearchParametersHandle CreateHandle(IDSelector? selector = null)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_SearchParameters_new(out IntPtr ptr, selector?.SafeHandle.DangerousGetHandle() ?? IntPtr.Zero)
        );

        return new FaissSearchParametersHandle(ptr);
    }

    public void Dispose()
    {
        SafeHandle.Dispose();
        GC.SuppressFinalize(this);
    }
}