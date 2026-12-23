using System.Runtime.InteropServices;
using Faiss.Cpu.Interfaces;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;
using Faiss.Interop.SafeHandles;

namespace Faiss.Cpu.AutoTune;

/// <summary>
/// Represents a parameter space for auto-tuning index parameters.
/// </summary>
public sealed class ParameterSpace : IDisposable
{
    private readonly FaissParameterSpaceHandle _handle;

    public ParameterSpace()
    {
        FaissErrorHandler.ThrowIfError(Native.faiss_ParameterSpace_new(out IntPtr ptr));

        _handle = new FaissParameterSpaceHandle(ptr);
    }

    /// <summary>
    /// Gets the total number of parameter combinations (product of range sizes).
    /// </summary>
    public int CombinationCount => (int)Native.faiss_ParameterSpace_n_combinations(_handle);

    /// <summary>
    /// Gets the string representation of a combination by index.
    /// </summary>
    /// <param name="cno">The combination index.</param>
    /// <returns>The name of the combination.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the space contains a range with no values.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="cno"/> is outside the combination count.</exception>
    public unsafe string GetCombinationName(int cno)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(cno);
        if (CombinationCount == 0) 
            throw new InvalidOperationException("The parameter space has no combinations because one of its ranges is empty.");

        if (cno >= CombinationCount)
            throw new ArgumentOutOfRangeException(nameof(cno), cno, $"Combination index must be < {CombinationCount}.");

        const int bufSize = 1000;
        byte* buf = stackalloc byte[bufSize];

        FaissErrorHandler.ThrowIfError(
            Native.faiss_ParameterSpace_combination_name(_handle, (UIntPtr)cno, buf, bufSize)
        );

        return Marshal.PtrToStringAnsi((IntPtr)buf)!;
    }

    /// <summary>
    /// Applies a parameter combination described by a string.
    /// </summary>
    /// <param name="index">The index to configure.</param>
    /// <param name="description">The parameter combination description (e.g., "nprobe=16,efSearch=128").</param>
    public void SetParameters(INativeIndex index, string description)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_ParameterSpace_set_index_parameters(_handle, index.Handle, description)
        );
    }

    /// <inheritdoc cref="SetParameter(INativeIndex, string, double)"/>
    public void SetParameter(INativeBinaryIndex index, string name, double value)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_ParameterSpace_set_index_parameter_binary(_handle, index.Handle, name, value)
        );
    }

    /// <summary>
    /// Applies a parameter combination by index number.
    /// </summary>
    /// <param name="index">The index to configure.</param>
    /// <param name="combinationNo">The combination index.</param>
    public void SetParameters(INativeIndex index, int combinationNo)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(combinationNo);
        if (CombinationCount == 0) 
            throw new InvalidOperationException("The parameter space has no combinations because one of its ranges is empty.");

        if (combinationNo >= CombinationCount)
            throw new ArgumentOutOfRangeException(nameof(combinationNo), combinationNo, $"Combination index must be < {CombinationCount}.");

        FaissErrorHandler.ThrowIfError(
            Native.faiss_ParameterSpace_set_index_parameters_cno(_handle, index.Handle, (UIntPtr)combinationNo)
        );
    }

    /// <summary>
    /// Sets a single parameter by name.
    /// </summary>
    /// <param name="index">The index to configure.</param>
    /// <param name="name">The name of the parameter.</param>
    /// <param name="value">The value to set.</param>
    public void SetParameter(INativeIndex index, string name, double value)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_ParameterSpace_set_index_parameter(_handle, index.Handle, name, value)
        );
    }

    /// <summary>
    /// Displays the parameter space description.
    /// </summary>
    public void Display() => Native.faiss_ParameterSpace_display(_handle);
    
    /// <summary>
    /// Adds a new, empty parameter range.
    /// </summary>
    /// <param name="name">The name of the parameter.</param>
    /// <returns>The added parameter range.</returns>
    /// <remarks>
    /// The C API exposes no way to populate a range's values (<c>faiss_ParameterSpace_add_range</c> only
    /// creates the named range), so the result always has zero values. A space containing an empty range
    /// has no enumerable combinations: use <see cref="SetParameter(INativeIndex, string, double)"/> or the string form of
    /// <see cref="SetParameters(INativeIndex, string)"/> to configure an index instead.
    /// </remarks>
    public ParameterRange AddRange(string name)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_ParameterSpace_add_range(_handle, name, out IntPtr rangePtr)
        );

        return new ParameterRange(rangePtr);
    }

    public void Dispose()
    {
        _handle.Dispose();
        GC.SuppressFinalize(this);
    }
}