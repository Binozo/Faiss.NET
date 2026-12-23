using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Faiss.Cpu.Indexes.Factory;
using Faiss.Cpu.Indexes.Mapped;
using Faiss.Cpu.Interfaces;
using Faiss.Cpu.Search.Parameters;
using Faiss.Cpu.Selectors;
using Faiss.Interfaces;
using Faiss.Models;

namespace Faiss.VectorData;

internal sealed class CachedFilterRecord(string layoutKey, object record)
{
    public string LayoutKey { get; } = layoutKey;
    public object Record { get; } = record;
}

internal sealed class StoredRecord
{
    private volatile CachedFilterRecord? _filterRecord;

    public required object Key { get; init; }
    public required Dictionary<string, object?> Data { get; init; }

    /// <summary>The vector as it was upserted. Only set when the index cannot give it back, see <see cref="FaissCollectionState.KeepsVectors"/>.</summary>
    public required Array? Vector { get; init; }

    /// <summary>The record as filters see it, without its vector. Building it is by far the slowest part of a filtered search. Must never leave the store.</summary>
    public CachedFilterRecord? FilterRecord
    {
        get => _filterRecord;
        set => _filterRecord = value;
    }
}

/// <remarks>Members are not synchronized. Callers must hold the read or the write lock.</remarks>
internal abstract class FaissCollectionState : IDisposable
{
    private const int MinNprobe = 8;

    // Below 39 vectors per list faiss considers the clustering to be unreliable, and more of them only make the training slower
    private const int TrainingVectorsPerList = 39;

    // An IVF index is trained again after this much growth, because the ideal number of lists depends on the number of vectors
    private const int RetrainingGrowth = 4;

    private int CopyBatchSize => Math.Min(10_000, Math.Max(1, Array.MaxLength / Dimensions));

    private readonly ReaderWriterLockSlim _lock = new();
    private readonly Lock _writers = new();
    private volatile bool _isDisposed;
    private volatile Task _training = Task.CompletedTask;

    // One bit per id, for deleted vectors that are still in the index.
    private byte[] _deletedBits = [];
    private long _deletedCount;
    private IDSelectorBitmap? _deleted;
    private IDSelectorNot? _notDeleted;

    private IIndex _index;
    private readonly bool _isHnsw;

    // Only used for IVF. There are no lists until the first training is done.
    private readonly int _trainingThreshold;
    private readonly Action? _onBeforeTraining;
    private readonly Action? _onIndexTrained;
    private long _nextTrainingCount;
    private long _nextCleanupCount;
    private bool _isTraining;
    private int _nlist;

    protected FaissCollectionState(string indexKind, string distanceFunction, int dimensions, FaissCollectionOptions options)
    {
        IndexKind = indexKind;
        DistanceFunction = distanceFunction;
        Dimensions = dimensions;

        _trainingThreshold = options.IvfTrainingThreshold;
        _nextTrainingCount = _trainingThreshold;
        _nextCleanupCount = _trainingThreshold;
        _onBeforeTraining = options.OnBeforeTraining;
        _onIndexTrained = options.OnIndexTrained;

        _index = FaissMapping.MapIndex(distanceFunction, indexKind, dimensions);
        _isHnsw = indexKind == Microsoft.Extensions.VectorData.IndexKind.Hnsw
            || indexKind.StartsWith("BHNSW", StringComparison.Ordinal)
            || (FaissMapping.IsCustomIndex(distanceFunction, indexKind)
                && _index is IndexIDMap2<GenericFloatIndex> mapped
                && mapped.SubIndex.GetFactoryDescription() is { } description
                && description.StartsWith("HNSW", StringComparison.Ordinal)
                && !description.Contains("Refine(", StringComparison.Ordinal));

        if (IsIvf)
        {
            // An IVF index cannot store anything before it was trained, so a flat index takes over until there is enough data.
            // We still create one just to make sure the distance function is supported.
            _index.Dispose();
            _index = FaissMapping.MapIndex(distanceFunction, Microsoft.Extensions.VectorData.IndexKind.Flat, dimensions);
        }
    }

    public static FaissCollectionState Create(string indexKind, string distanceFunction, int dimensions, Type keyType, IReadOnlyDictionary<string, Type> dataTypes, FaissCollectionOptions options)
        => distanceFunction == Microsoft.Extensions.VectorData.DistanceFunction.HammingDistance
            ? new BinaryFaissCollectionState(indexKind, distanceFunction, dimensions, options) { KeyType = keyType, DataTypes = dataTypes }
            : new FloatFaissCollectionState(indexKind, distanceFunction, dimensions, options) { KeyType = keyType, DataTypes = dataTypes };

    public string IndexKind { get; }

    public string DistanceFunction { get; }

    public int Dimensions { get; }

    public required Type KeyType { get; init; }

    /// <summary>Types of the data properties by their storage names.</summary>
    public required IReadOnlyDictionary<string, Type> DataTypes { get; init; }

    public Dictionary<object, long> KeyToId { get; } = new();
    public Dictionary<long, StoredRecord> Records { get; } = new();

    public bool IsDisposed => _isDisposed;

    /// <summary>The most recent training of the IVF index.</summary>
    public Task Training => _training;

    private long _nextId;

    private bool IsHnsw => _isHnsw;
    private bool IsIvf => IndexKind == Microsoft.Extensions.VectorData.IndexKind.IvfFlat;
    protected bool IsTrainedIvf => _nlist > 0;

    private bool IsAppendOnly => IsHnsw || (IsTrainedIvf && !KeepsVectors) || FaissMapping.IsCustomIndex(DistanceFunction, IndexKind);

    /// <summary>Whether the ideal number of lists has changed a lot, or at least half of the vectors in the index are deleted ones.</summary>
    private bool NeedsTraining => IsIvf && !IsDisposed
        && (Records.Count >= _nextTrainingCount || (IsTrainedIvf && _deletedCount >= Math.Max(_nextCleanupCount, Records.Count)));

    /// <summary>
    /// Cosine indexes only hold the normalized vector. A binary IVF index cannot exclude deleted vectors while searching,
    /// so they have to be removed, and then it cannot look up vectors by id.
    /// </summary>
    private bool KeepsVectors => (IsIvf && !SupportsIvfSelector)
        || DistanceFunction is Microsoft.Extensions.VectorData.DistanceFunction.CosineSimilarity or Microsoft.Extensions.VectorData.DistanceFunction.CosineDistance;

    public void EnterReadLock() => _lock.EnterReadLock();

    public void ExitReadLock() => _lock.ExitReadLock();

    public void EnterWriteLock()
    {
        _writers.Enter();
        try
        {
            _lock.EnterWriteLock();
        }
        catch
        {
            _writers.Exit();
            throw;
        }
    }

    public void ExitWriteLock()
    {
        _lock.ExitWriteLock();
        _writers.Exit();
    }

    public void Upsert(object[] keys, Array[] vectors, Dictionary<string, object?>[] data)
    {
        long[] ids = new long[keys.Length];
        for (int i = 0; i < ids.Length; i++)
            ids[i] = _nextId++;

        // Everything that can fail on bad input comes first, so that a failure keeps the previous records
        Add(_index, vectors, ids);

        List<long> replacedIds = new();
        for (int i = 0; i < ids.Length; i++)
        {
            if (KeyToId.TryGetValue(keys[i], out long replacedId))
            {
                Records.Remove(replacedId);
                replacedIds.Add(replacedId);
            }

            KeyToId[keys[i]] = ids[i];
            Records[ids[i]] = new StoredRecord { Key = keys[i], Data = data[i], Vector = KeepsVectors ? vectors[i] : null };
        }

        RemoveFromIndex(replacedIds);
        StartTrainingIfNeeded();
    }

    public void Delete(IEnumerable<object> keys)
    {
        List<long> ids = new();
        foreach (object key in keys)
        {
            if (!KeyToId.Remove(key, out long id))
                continue;

            Records.Remove(id);
            ids.Add(id);
        }

        RemoveFromIndex(ids);
        StartTrainingIfNeeded();
    }

    /// <summary>
    /// Fills <paramref name="distances"/> and <paramref name="labels"/> with the closest vectors, best first.
    /// Their length is the number of requested results and must not exceed the number of candidates.
    /// </summary>
    /// <param name="options">The search effort starts with what they define and is raised until enough results are found.</param>
    /// <returns>The number of results found.</returns>
    public int Search(Array query, HashSet<long>? allowedIds, FaissCollectionOptions options, Span<float> distances, Span<long> labels)
    {
        if (labels.IsEmpty)
            return 0;

        if (allowedIds is not null && IsTrainedIvf && !SupportsIvfSelector)
            return SearchExact(query, allowedIds, distances, labels);

        using var allowed = allowedIds is null ? null : new IDSelectorBatch(allowedIds.ToArray());
        IDSelector? selector = (IDSelector?)allowed ?? _notDeleted;

        int effort = IsHnsw ? Math.Max(options.HnswEfSearch, labels.Length) : Math.Min(_nlist, Math.Max(MinNprobe, (int)Math.Ceiling(_nlist * options.IvfSearchRatio)));
        int maxEffort = IsHnsw ? (int)Math.Min(_index.TotalCount, int.MaxValue) : _nlist;

        while (true)
        {
            using SearchParameters? parameters =
                IsHnsw ? new SearchParametersHNSW(effort, selector) :
                IsTrainedIvf ? new SearchParametersIVF(effort, selector: selector) :
                selector is not null ? new SearchParameters(selector) : null;

            Search(_index, query, parameters, distances, labels);

            int found = labels.IndexOf(-1);
            if (found < 0)
                return labels.Length;

            // Some vectors may be unreachable in a HNSW graph, for example when there are many duplicates
            if (effort >= maxEffort)
                return IsHnsw ? SearchExact(query, allowedIds ?? (IReadOnlyCollection<long>)Records.Keys, distances, labels) : found;

            effort = (int)Math.Min(effort * 4L, maxEffort);
        }
    }

    public Array GetVector(long id) => Records[id].Vector is { } vector ? (Array)vector.Clone() : Reconstruct(_index, id);

    /// <summary>Unlike <see cref="GetVector"/>, this may return the stored vector itself. It must not be modified.</summary>
    private Array ReadVector(long id) => Records[id].Vector ?? Reconstruct(_index, id);

    /// <summary>Whether a search in a trained IVF index can be limited to certain ids.</summary>
    protected abstract bool SupportsIvfSelector { get; }

    protected abstract void Add(IIndex index, Array[] vectors, long[] ids);

    protected abstract void Remove(IIndex index, IDSelector selector);

    protected abstract void Train(IIndex index, int count, Array vectors);

    protected abstract Array CreateBuffer(int length);

    protected abstract void Search(IIndex index, Array query, SearchParameters? parameters, Span<float> distances, Span<long> labels);

    protected abstract Array Reconstruct(IIndex index, long id);

    private int SearchExact(Array query, IReadOnlyCollection<long> ids, Span<float> distances, Span<long> labels)
    {
        string exactDistance = FaissMapping.IsCustomIndex(DistanceFunction, IndexKind) && this is FloatFaissCollectionState
            ? ((IFloatIndex)_index).Metric switch
            {
                MetricType.InnerProduct => Microsoft.Extensions.VectorData.DistanceFunction.DotProductSimilarity,
                MetricType.L1 => Microsoft.Extensions.VectorData.DistanceFunction.ManhattanDistance,
                _ => Microsoft.Extensions.VectorData.DistanceFunction.EuclideanSquaredDistance,
            }
            : DistanceFunction;

        using IIndex index = FaissMapping.MapIndex(exactDistance, Microsoft.Extensions.VectorData.IndexKind.Flat, Dimensions);
        int chunkSize = Math.Min(1024, CopyBatchSize);
        foreach (long[] chunk in ids.Chunk(chunkSize))
            Add(index, Array.ConvertAll(chunk, ReadVector), chunk);

        Search(index, query, null, distances, labels);

        int found = labels.IndexOf(-1);
        return found < 0 ? labels.Length : found;
    }

    private void StartTrainingIfNeeded()
    {
        if (_isTraining || !NeedsTraining)
            return;

        _isTraining = true;
        _training = Task.Factory.StartNew(TrainWhileNeeded, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
    }

    /// <summary>
    /// Swaps the current index lock-free by a newly trained one as soon as it finishes in the background.
    /// </summary>
    private void TrainWhileNeeded()
    {
        bool isNeeded = true;
        while (isNeeded)
        {
            bool failed = false;
            try
            {
                TrainNewIndex();
            }
            catch (Exception exception)
            {
                failed = true;
                if (!IsDisposed)
                    Trace.TraceWarning($"Training an IVF index failed, the previous index stays in use: {exception}");
            }

            EnterWriteLock();
            try
            {
                if (failed)
                {
                    _nextTrainingCount = Math.Max(_trainingThreshold, 2L * Records.Count);
                    _nextCleanupCount = Math.Max(_trainingThreshold, 2L * _deletedCount);
                }

                // A lot may have been added or deleted in the meantime
                isNeeded = _isTraining = NeedsTraining;
            }
            finally
            {
                ExitWriteLock();
            }
        }
    }

    private void TrainNewIndex()
    {
        long nextId = 0;
        long[] ids = SelectNewIds(ref nextId);
        int count = ids.Length;

        // After many deletions, comparing all vectors may be the better choice again
        int nlist = 0;
        IIndex index = count < _trainingThreshold
            ? FaissMapping.MapIndex(DistanceFunction, Microsoft.Extensions.VectorData.IndexKind.Flat, Dimensions)
            : CreateTrainedIndex(ids, out nlist);

        try
        {
            // Catches up with most of the changes before blocking anyone
            List<long> indexedIds = new(count);
            bool isFirst = true;
            while (true)
            {
                foreach (long[] chunk in ids.Chunk(CopyBatchSize))
                {
                    var (liveIds, vectors) = ReadVectors(chunk);
                    if (liveIds.Length > 0)
                        Add(index, vectors, liveIds);
                    indexedIds.AddRange(liveIds);
                }

                if (!isFirst && ids.Length <= CopyBatchSize)
                    break;

                isFirst = false;
                ids = SelectNewIds(ref nextId);
            }

            _onIndexTrained?.Invoke();

            EnterWriteLock();
            try
            {
                if (IsDisposed)
                    return;

                foreach (long[] chunk in Records.Keys.Where(id => id >= nextId).Chunk(CopyBatchSize))
                    Add(index, Array.ConvertAll(chunk, ReadVector), chunk);

                (_index, index) = (index, _index);
                _nlist = nlist;
                _nextTrainingCount = nlist == 0 ? _trainingThreshold : Math.Max(_trainingThreshold, (long)RetrainingGrowth * count);
                _nextCleanupCount = _trainingThreshold;

                // What was deleted before is not part of the new index
                ClearDeleted();
                RemoveFromIndex(indexedIds.Where(id => !Records.ContainsKey(id)).ToList());
            }
            finally
            {
                ExitWriteLock();
            }
        }
        finally
        {
            // Either the previous index or a new one that is not needed anymore
            index.Dispose();
        }
    }

    private IIndex CreateTrainedIndex(long[] ids, out int nlist)
    {
        nlist = (int)Math.Clamp(4 * Math.Sqrt(ids.Length), 1, Math.Max(1, ids.Length / TrainingVectorsPerList));

        long[] sample = [.. ids];
        new Random(1).Shuffle(sample);
        int sampleSize = (int)Math.Min(Math.Min((long)nlist * TrainingVectorsPerList, Array.MaxLength / Dimensions), sample.Length);

        Array buffer = CreateBuffer(sampleSize * Dimensions);
        _onBeforeTraining?.Invoke();

        int count = 0;
        foreach (long[] chunk in sample.Take(sampleSize).Chunk(CopyBatchSize))
            foreach (Array vector in ReadVectors(chunk).Vectors)
                Array.Copy(vector, 0, buffer, count++ * Dimensions, Dimensions);

        // If everything was deleted in the meantime, fall back to a flat index instead of failing Train(0)
        if (count == 0)
        {
            nlist = 0;
            return FaissMapping.MapIndex(DistanceFunction, Microsoft.Extensions.VectorData.IndexKind.Flat, Dimensions);
        }

        // Some may have been deleted in the meantime, and faiss needs at least one vector per list
        nlist = Math.Clamp(count, 1, nlist);

        IIndex index = FaissMapping.MapIndex(DistanceFunction, IndexKind, Dimensions, nlist);
        try
        {
            Train(index, count, buffer);
            return index;
        }
        catch
        {
            index.Dispose();
            throw;
        }
    }

    /// <summary>Everything that was added since the last call.</summary>
    private long[] SelectNewIds(ref long nextId)
    {
        EnterReadLock();
        try
        {
            long firstId = nextId;
            nextId = _nextId;
            return firstId == nextId ? [] : Records.Keys.Where(id => id >= firstId).ToArray();
        }
        finally
        {
            ExitReadLock();
        }
    }

    /// <summary>Skips what was deleted in the meantime.</summary>
    private (long[] Ids, Array[] Vectors) ReadVectors(long[] ids)
    {
        EnterReadLock();
        try
        {
            long[] liveIds = Array.FindAll(ids, Records.ContainsKey);
            return (liveIds, Array.ConvertAll(liveIds, ReadVector));
        }
        finally
        {
            ExitReadLock();
        }
    }

    private void RemoveFromIndex(List<long> ids)
    {
        if (ids.Count == 0)
            return;

        if (!IsAppendOnly)
        {
            using var selector = new IDSelectorBatch(ids.ToArray());
            Remove(_index, selector);
            return;
        }

        int neededLength = checked((int)(ids.Max() >> 3) + 1);
        if (neededLength > _deletedBits.Length)
            Array.Resize(ref _deletedBits, (int)Math.Clamp(2L * _deletedBits.Length, neededLength, Math.Max(neededLength, Array.MaxLength)));

        foreach (long id in ids)
            _deletedBits[id >> 3] |= (byte)(1 << (int)(id & 7));
        _deletedCount += ids.Count;

        var deleted = new IDSelectorBitmap(_deletedBits);
        DisposeSelectors();
        _deleted = deleted;
        _notDeleted = new IDSelectorNot(deleted);
    }

    private void ClearDeleted()
    {
        DisposeSelectors();
        _deletedBits = [];
        _deletedCount = 0;
    }

    public void Dispose()
    {
        EnterWriteLock();
        try
        {
            _isDisposed = true;
            ClearDeleted();
            _index.Dispose();

            Records.Clear();
            Records.TrimExcess();
            KeyToId.Clear();
            KeyToId.TrimExcess();
        }
        finally
        {
            ExitWriteLock();
        }
    }

    private void DisposeSelectors()
    {
        _notDeleted?.Dispose();
        _deleted?.Dispose();
        _notDeleted = null;
        _deleted = null;
    }

    protected static T[] Flatten<T>(Array[] vectors, int dimensions)
    {
        T[] buffer = ArrayPool<T>.Shared.Rent(checked(vectors.Length * dimensions));
        for (int i = 0; i < vectors.Length; i++)
            Array.Copy(vectors[i], 0, buffer, i * dimensions, dimensions);

        return buffer;
    }
}

internal sealed class FloatFaissCollectionState(string indexKind, string distanceFunction, int dimensions, FaissCollectionOptions options) : FaissCollectionState(indexKind, distanceFunction, dimensions, options)
{
    protected override bool SupportsIvfSelector => true;

    protected override void Add(IIndex index, Array[] vectors, long[] ids)
    {
        float[] buffer = Flatten<float>(vectors, Dimensions);
        try
        {
            ((IIDMappedFloatIndex)index).Add(vectors.Length, buffer, ids);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }
    }

    protected override void Remove(IIndex index, IDSelector selector) => ((IIDRemovableFloatIndex)index).RemoveIds(selector);

    protected override void Train(IIndex index, int count, Array vectors) => ((ITrainableFloatIndex)index).Train(count, ((float[])vectors).AsMemory(0, count * Dimensions));

    protected override Array CreateBuffer(int length) => new float[length];

    protected override void Search(IIndex index, Array query, SearchParameters? parameters, Span<float> distances, Span<long> labels)
    {
        if (parameters is null)
            ((IFloatIndex)index).Search(1, (float[])query, labels.Length, distances, labels);
        else
            ((IParamsFloatSearchIndex)index).SearchWithParams(1, (float[])query, labels.Length, parameters, distances, labels);
    }

    protected override Array Reconstruct(IIndex index, long id) => ((IReconstructFloatIndex)index).Reconstruct(id);
}

internal sealed class BinaryFaissCollectionState(string indexKind, string distanceFunction, int dimensions, FaissCollectionOptions options) : FaissCollectionState(indexKind, distanceFunction, dimensions, options)
{
    // faiss does not support selectors for IVF indexes
    protected override bool SupportsIvfSelector => false;

    protected override void Add(IIndex index, Array[] vectors, long[] ids)
    {
        byte[] buffer = Flatten<byte>(vectors, Dimensions);
        try
        {
            ((IIDMappedBinaryIndex)index).Add(vectors.Length, buffer, ids);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    protected override void Remove(IIndex index, IDSelector selector) => ((IIDRemovableBinaryIndex)index).RemoveIds(selector);

    protected override void Train(IIndex index, int count, Array vectors) => ((ITrainableBinaryIndex)index).Train(count, ((byte[])vectors).AsMemory(0, count * Dimensions));

    protected override Array CreateBuffer(int length) => new byte[length];

    protected override void Search(IIndex index, Array query, SearchParameters? parameters, Span<float> distances, Span<long> labels)
    {
        int[] buffer = ArrayPool<int>.Shared.Rent(labels.Length);
        try
        {
            if (parameters is null)
                ((IBinaryIndex)index).Search(1, (byte[])query, labels.Length, buffer, labels);
            else
                ((IParamsBinarySearchIndex)index).SearchWithParams(1, (byte[])query, labels.Length, parameters, buffer, labels);

            for (int i = 0; i < labels.Length; i++)
                distances[i] = buffer[i];
        }
        finally
        {
            ArrayPool<int>.Shared.Return(buffer);
        }
    }

    protected override Array Reconstruct(IIndex index, long id) => ((IReconstructBinaryIndex)index).Reconstruct(id);
}
