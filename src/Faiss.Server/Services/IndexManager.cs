using System.Collections.Concurrent;
using System.Diagnostics;
using Faiss.Cpu.Factory;
using Faiss.Cpu.Indexes.Factory;
using Faiss.Cpu.Interfaces;
using Faiss.Cpu.Search.Parameters;
using Faiss.Cpu.Selectors;
using Faiss.Exceptions;
using Faiss.Interfaces;
using Faiss.Server.Exceptions;
using Faiss.Server.Models;

namespace Faiss.Server.Services;

abstract class IndexEntry : IDisposable
{
    private readonly ReaderWriterLockSlim _lock = new();
    private readonly IIndex _index;
    private IndexStatistics _statistics;
    private readonly bool _exclusiveReads;
    private bool _disposed;

    public readonly IndexInfo Info;

    private protected IndexEntry(IIndex index, bool exclusiveReads = false)
    {
        _index = index;
        _exclusiveReads = exclusiveReads;

        string factoryString = index switch
        {
            IFactoryDescribableFloatIndex factoryIndex => factoryIndex.GetFactoryDescription() ?? throw new InvalidOperationException("This float index does not support retrieving the factory description"),
            IFactoryDescribableBinaryIndex factoryIndex => factoryIndex.GetFactoryDescription() ?? throw new InvalidOperationException("This binary index does not support retrieving the factory description"),
            _ => throw new ArgumentException("Index does not support retrieving factory description", nameof(index))
        };

        Info = new IndexInfo
        {
            IndexKind = index switch
            {
                IFloatIndex => IndexKind.Float,
                IBinaryIndex => IndexKind.Binary,
                _ =>  throw new ArgumentException("Unknown index", nameof(index))
            },
            FactoryString = factoryString,
            Dimension = index.Dimensions,
            MetricType = index.Metric,
            Capabilities = index switch
            {
                IFloatIndex floatIndex => GetCapabilities(floatIndex),
                IBinaryIndex binaryIndex => GetCapabilities(binaryIndex),
                _ => throw new ArgumentException("Unknown index", nameof(index))
            }
        };

        _statistics = new IndexStatistics
        {
            NTotal = index.TotalCount,
            IsTrained = IsTrained(index),
        };
    }

    public IndexStatistics Statistics => Volatile.Read(ref _statistics);

    public void Reset()
    {
        using (EnterWrite())
        {
            try
            {
                _index.Reset();
            }
            finally
            {
                RefreshStatistics();
            }
        }
    }

    private protected LockScope EnterRead()
    {
        if (_exclusiveReads)
            return EnterWrite();

        _lock.EnterReadLock();
        if (_disposed)
        {
            _lock.ExitReadLock();
            throw new ObjectDisposedException(GetType().Name);
        }

        return new LockScope(_lock, write: false);
    }

    private protected LockScope EnterWrite()
    {
        _lock.EnterWriteLock();
        if (_disposed)
        {
            _lock.ExitWriteLock();
            throw new ObjectDisposedException(GetType().Name);
        }

        return new LockScope(_lock, write: true);
    }

    private protected void RefreshStatistics()
    {
        Debug.Assert(_lock.IsWriteLockHeld);

        var current = _statistics;
        var nTotal = _index.TotalCount;
        var isTrained = IsTrained(_index);

        if (current.NTotal == nTotal && current.IsTrained == isTrained)
            return;

        Volatile.Write(ref _statistics, current with { NTotal = nTotal, IsTrained = isTrained });
    }

    private static bool IsTrained(IIndex index) => index is not ITrainableIndex trainable || trainable.IsTrained;

    private static IndexCapabilities GetCapabilities(IFloatIndex index)
    {
        var caps = IndexCapabilities.Search | IndexCapabilities.Assign;
        if (index is IParamsFloatSearchIndex) caps |= IndexCapabilities.SearchParams;
        if (index is IRangeSearchFloatIndex) caps |= IndexCapabilities.RangeSearch;
        if (index is IReconstructFloatIndex) caps |= IndexCapabilities.Reconstruct;
        if (index is IIDSequentialFloatIndex) caps |= IndexCapabilities.Add;
        if (index is IIDMappedFloatIndex) caps |= IndexCapabilities.AddWithIds;
        if (index is ITrainableFloatIndex) caps |= IndexCapabilities.Train;
        if (index is IIDRemovableFloatIndex) caps |= IndexCapabilities.RemoveIds;
        return caps;
    }

    private static IndexCapabilities GetCapabilities(IBinaryIndex index)
    {
        var caps = IndexCapabilities.Search | IndexCapabilities.Assign;
        if (index is IParamsBinarySearchIndex) caps |= IndexCapabilities.SearchParams;
        if (index is IRangeSearchBinaryIndex) caps |= IndexCapabilities.RangeSearch;
        if (index is IReconstructBinaryIndex) caps |= IndexCapabilities.Reconstruct;
        if (index is IIDSequentialBinaryIndex) caps |= IndexCapabilities.Add;
        if (index is IIDMappedBinaryIndex) caps |= IndexCapabilities.AddWithIds;
        if (index is ITrainableBinaryIndex) caps |= IndexCapabilities.Train;
        if (index is IIDRemovableBinaryIndex) caps |= IndexCapabilities.RemoveIds;
        return caps;
    }

    public void Dispose()
    {
        _lock.EnterWriteLock();
        try
        {
            if (_disposed)
                return;

            _disposed = true;
            _index.Dispose();
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }

    private protected readonly ref struct LockScope(ReaderWriterLockSlim @lock, bool write)
    {
        public void Dispose()
        {
            if (write)
                @lock.ExitWriteLock();
            else
                @lock.ExitReadLock();
        }
    }
}

abstract class IndexEntry<TIndex> : IndexEntry where TIndex : IIndex
{
    private readonly TIndex _index;

    private protected IndexEntry(TIndex index, bool exclusiveReads)
        : base(index, exclusiveReads) => _index = index;

    private protected TResult Read<TState, TResult>(TState state, Func<TIndex, TState, TResult> op)
        where TState : allows ref struct
    {
        using (EnterRead())
            return op(_index, state);
    }

    private protected TResult Write<TState, TResult>(TState state, Func<TIndex, TState, TResult> op)
        where TState : allows ref struct
    {
        using (EnterWrite())
        {
            try
            {
                return op(_index, state);
            }
            finally
            {
                RefreshStatistics();
            }
        }
    }

    private protected void Write<TState>(TState state, Action<TIndex, TState> op)
        where TState : allows ref struct
    {
        using (EnterWrite())
        {
            try
            {
                op(_index, state);
            }
            finally
            {
                RefreshStatistics();
            }
        }
    }
}

sealed class FloatIndexEntry : IndexEntry<IFloatIndex>
{
    public FloatIndexEntry(IFloatIndex index, bool? exclusiveReads = null)
        : base(index, exclusiveReads ?? index is IGpuIndex)
    {
    }

    public TResult Read<TResult>(Func<FloatReadView, TResult> op)
        => Read(op, static (index, op) => op(new FloatReadView(index)));

    public TResult Write<TResult>(Func<FloatWriteView, TResult> op)
        => Write(op, static (index, op) => op(new FloatWriteView(index)));

    public void Write(Action<FloatWriteView> op)
        => Write(op, static (index, op) => op(new FloatWriteView(index)));
}

sealed class BinaryIndexEntry : IndexEntry<IBinaryIndex>
{
    public BinaryIndexEntry(IBinaryIndex index, bool? exclusiveReads = null)
        : base(index, exclusiveReads ?? false)
    {
    }

    public TResult Read<TResult>(Func<BinaryReadView, TResult> op)
        => Read(op, static (index, op) => op(new BinaryReadView(index)));

    public TResult Write<TResult>(Func<BinaryReadView, TResult> op)
        => Write(op, static (index, op) => op(new BinaryReadView(index)));

    public void Write(Action<BinaryWriteView> op)
        => Write(op, static (index, op) => op(new BinaryWriteView(index)));
}

static class IndexViews
{
    public static T Require<T>(IIndex index, IndexCapabilities cap) where T : class
        => index as T ?? throw new IndexCapabilityException(cap);

    public static long VectorCount(int length, int vectorSize)
        => length % vectorSize == 0
            ? length / vectorSize
            : throw new ArgumentException($"Length {length} is not a multiple of vector size {vectorSize}.");
}

public readonly ref struct FloatReadView
{
    private readonly IFloatIndex _index;
    internal FloatReadView(IFloatIndex index) => _index = index;

    public int Dimension => _index.Dimensions;

    public void Search(ReadOnlySpan<float> queries, int k, Span<float> distances, Span<long> labels)
        => _index.Search(VectorCount(queries), queries, k, distances, labels);

    public void SearchWithParams(ReadOnlySpan<float> queries, int k, SearchParameters p, Span<float> d, Span<long> l)
        => Require<IParamsFloatSearchIndex>(IndexCapabilities.SearchParams)
            .SearchWithParams(VectorCount(queries), queries, k, p, d, l);

    private T Require<T>(IndexCapabilities cap) where T : class
        => _index as T ?? throw new IndexCapabilityException(cap);

    internal long VectorCount(ReadOnlySpan<float> v)
        => v.Length % _index.Dimensions == 0
            ? v.Length / _index.Dimensions
            : throw new ArgumentException($"Length {v.Length} is not a multiple of dimension {_index.Dimensions}.");
}

public readonly ref struct FloatWriteView
{
    private readonly IFloatIndex _index;
    internal FloatWriteView(IFloatIndex index) => _index = index;

    public FloatReadView Read => new(_index);

    public void Add(ReadOnlySpan<float> vectors)
    {
        var add = IndexViews.Require<IIDSequentialFloatIndex>(_index, IndexCapabilities.Add);
        ThrowIfNotTrained();
        add.Add(Read.VectorCount(vectors), vectors);
    }

    public void Train(ReadOnlyMemory<float> vectors)
    {
        var trainable = IndexViews.Require<ITrainableFloatIndex>(_index, IndexCapabilities.Train);
        if (trainable.IsTrained) throw new IndexAlreadyTrainedException();
        trainable.Train(Read.VectorCount(vectors.Span), vectors);
    }

    public long RemoveIds(IDSelector selector)
        => IndexViews.Require<IIDRemovableFloatIndex>(_index, IndexCapabilities.RemoveIds).RemoveIds(selector);

    private void ThrowIfNotTrained()
    {
        if (_index is ITrainableIndex { IsTrained: false }) throw new IndexNotTrainedException();
    }
}

public readonly ref struct BinaryReadView
{
    private readonly IBinaryIndex _index;
    internal BinaryReadView(IBinaryIndex index) => _index = index;

    public int Dimension => _index.Dimensions;

    public void Search(ReadOnlySpan<byte> queries, int k, Span<int> distances, Span<long> labels)
        => _index.Search(VectorCount(queries), queries, k, distances, labels);

    public void SearchWithParams(ReadOnlySpan<float> queries, int k, SearchParameters p, Span<float> d, Span<long> l)
        => Require<IParamsFloatSearchIndex>(IndexCapabilities.SearchParams)
            .SearchWithParams(VectorCount(queries), queries, k, p, d, l);

    private T Require<T>(IndexCapabilities cap) where T : class
        => _index as T ?? throw new IndexCapabilityException(cap);

    internal long VectorCount(ReadOnlySpan<float> v)
        => v.Length % _index.Dimensions == 0
            ? v.Length / _index.Dimensions
            : throw new ArgumentException($"Length {v.Length} is not a multiple of dimension {_index.Dimensions}.");

    internal long VectorCount(ReadOnlySpan<byte> v)
        => v.Length % _index.CodeSize == 0
            ? v.Length / _index.CodeSize
            : throw new ArgumentException($"Length {v.Length} is not a multiple of dimension {_index.CodeSize}.");
}

public readonly ref struct BinaryWriteView
{
    private readonly IBinaryIndex _index;
    internal BinaryWriteView(IBinaryIndex index) => _index = index;

    public BinaryReadView Read => new(_index);

    public void Add(ReadOnlySpan<byte> vectors)
    {
        var add = IndexViews.Require<IIDSequentialBinaryIndex>(_index, IndexCapabilities.Add);
        ThrowIfNotTrained();
        add.Add(Read.VectorCount(vectors), vectors);
    }

    public void Train(ReadOnlyMemory<float> vectors)
    {
        var trainable = IndexViews.Require<ITrainableFloatIndex>(_index, IndexCapabilities.Train);
        if (trainable.IsTrained) throw new IndexAlreadyTrainedException();
        trainable.Train(Read.VectorCount(vectors.Span), vectors);
    }

    public long RemoveIds(IDSelector selector)
        => IndexViews.Require<IIDRemovableFloatIndex>(_index, IndexCapabilities.RemoveIds).RemoveIds(selector);

    private void ThrowIfNotTrained()
    {
        if (_index is ITrainableIndex { IsTrained: false }) throw new IndexNotTrainedException();
    }
}

public class IndexManager : IDisposable
{
    private readonly ConcurrentDictionary<Guid, IndexEntry> _indexes = new();

    public IReadOnlyList<IndexSnapshot> List()
        =>
        [
            .. _indexes.Select(x => new IndexSnapshot
            {
                Id = x.Key,
                Info = x.Value.Info,
                Stats = x.Value.Statistics,
            })
        ];

    public IndexSnapshot? GetById(Guid id) => _indexes.TryGetValue(id, out var entry)
        ? new IndexSnapshot
        {
            Id = id,
            Info = entry.Info,
            Stats = entry.Statistics,
        }
        : null;
    
    private FloatIndexEntry GetFloat(Guid id)
    {
        if (!_indexes.TryGetValue(id, out var entry))
            throw new IndexNotFoundException(id);

        return entry as FloatIndexEntry
               ?? throw new IndexKindMismatchException(id, IndexKind.Float, entry.Info.IndexKind);
    }
    
    private BinaryIndexEntry GetBinary(Guid id)
    {
        if (!_indexes.TryGetValue(id, out var entry))
            throw new IndexNotFoundException(id);

        return entry as BinaryIndexEntry
               ?? throw new IndexKindMismatchException(id, IndexKind.Binary, entry.Info.IndexKind);
    }

    public TResult Read<TResult>(Guid id, Func<FloatReadView, TResult> op) => GetFloat(id).Read(op);

    public TResult Write<TResult>(Guid id, Func<FloatWriteView, TResult> op) => GetFloat(id).Write(op);

    public void Write(Guid id, Action<FloatWriteView> op) => GetFloat(id).Write(op);

    public void Write(Guid id, Action<BinaryWriteView> op) => GetBinary(id).Write(op);
    
    public bool RemoveById(Guid id) => _indexes.TryRemove(id, out _);

    public IndexSnapshot Create(string description, int dimension, IndexKind kind)
    {
        Guid guid = Guid.NewGuid();
        IIndex newIndex;
        try
        {
            newIndex = kind switch
            {
                IndexKind.Float => IndexFactory.Create<GenericFloatIndex>(description, dimension),
                IndexKind.Binary => BinaryIndexFactory.Create<GenericBinaryIndex>(description, dimension),
                _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown index kind."),
            };
        }
        catch (FaissNativeException ex)
        {
            throw new InvalidIndexDescriptionException(description, dimension, ex);
        }

        try
        {
            IndexEntry indexEntry = newIndex switch
            {
                IFloatIndex floatIndex => new FloatIndexEntry(floatIndex),
                IBinaryIndex binaryIndex => new BinaryIndexEntry(binaryIndex),
                _ => throw new UnreachableException(),
            };
            while (!_indexes.TryAdd(guid, indexEntry))
            {
                guid = Guid.NewGuid();
            }

            return new IndexSnapshot
            {
                Id = guid,
                Info = indexEntry.Info,
                Stats = indexEntry.Statistics,
            };
        }
        catch
        {
            newIndex.Dispose();
            throw;
        }
    }

    public void Dispose() => _indexes.Values.ToList().ForEach(index => index.Dispose());
}