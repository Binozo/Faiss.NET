using Faiss.Cpu.Indexes;
using Faiss.Cpu.Search.Parameters;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;

namespace Faiss.Cpu.Interfaces;

public interface IParamsFloatSearchIndex : IFloatIndex, INativeIndex
{
    /// <summary>
    /// Searches the index with the given params.
    /// </summary>
    /// <param name="count">Number of query vectors.</param>
    /// <param name="queryVectors">Query vectors (count * dimension)</param>
    /// <param name="k">Neighbors to return per query</param>
    /// <param name="parameters">Search options. Must not be used by another search at the same time, see <see cref="SearchParameters"/>.</param>
    /// <param name="distances">Out: count * k floats, needs to be allocated by user</param>
    /// <param name="labels">Out: count * k floats, needs to be allocated by user. A `-1` label marks the end of the result set.</param>
    /// <exception cref="NotSupportedException">
    /// <paramref name="parameters"/> carries an <c>IDSelector</c> on an GPU index which is ignored by Faiss.
    /// </exception>
    public void SearchWithParams(long count, ReadOnlySpan<float> queryVectors, int k, SearchParameters parameters, Span<float> distances, Span<long> labels);
}

internal static class ParamsFloatSearchIndexImpl
{
    public static void SearchWithParams(INativeIndex index, long count, ReadOnlySpan<float> queryVectors, int k, SearchParameters parameters, Span<float> distances, Span<long> labels)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        (index as FloatIndex)?.ThrowIfKUnsupported(k);

        if (parameters.HasSelector && index is IGpuIndex)
            throw new NotSupportedException("GPU indexes do not support IDSelector and thus it would be ignored causing an unfiltered result");

        long queryLength = checked(count * index.Dimensions);
        long resultLength = checked(count * k);

        if (queryVectors.Length < queryLength)
            throw new ArgumentException($"Query span too small. Expected {queryLength}, got {queryVectors.Length}.", nameof(queryVectors));

        if (distances.Length < resultLength)
            throw new ArgumentException($"Distance span too small. Expected {resultLength}, got {distances.Length}.", nameof(distances));

        if (labels.Length < resultLength)
            throw new ArgumentException($"Label span too small. Expected {resultLength}, got {labels.Length}.", nameof(labels));

        unsafe
        {
            fixed (float* pQuery = queryVectors)
            fixed (float* pDistances = distances)
            fixed (long* pLabels = labels)
            {
                FaissErrorHandler.ThrowIfError(
                    Native.faiss_Index_search_with_params(index.Handle, count, pQuery, k, parameters.SafeHandle, pDistances, pLabels)
                );
            }
        }
    }
}
