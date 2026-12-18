using System;
using System.Buffers;
using System.Collections.Generic;
using System.Threading;
using Faiss.Cpu.Interfaces;
using Faiss.Cpu.Search.Parameters;
using Faiss.Cpu.Selectors;
using Faiss.Interfaces;

namespace Faiss.VectorData;

internal sealed class StoredRecord
{
    public required object Key { get; init; }
    public required Dictionary<string, object?> Data { get; init; }
}

internal abstract class FaissCollectionState : IDisposable
{
    public required string IndexKind { get; init; }

    public required string DistanceFunction { get; init; }

    public abstract IIndex Index { get; }

    public ReaderWriterLockSlim Lock { get; } = new();

    public Dictionary<object, long> KeyToId { get; } = new();
    public Dictionary<long, StoredRecord> Records { get; } = new();
    public long NextId;

    public void Dispose()
    {
        Lock.EnterWriteLock();
        try
        {
            DisposeCore();
            Index.Dispose();
        }
        finally { Lock.ExitWriteLock(); }
    }

    protected virtual void DisposeCore() { }
}

internal class FloatFaissCollectionState(IIDMappedFloatIndex index) : FaissCollectionState
{
    public override IIDMappedFloatIndex Index { get; } = index;
}

internal sealed class AppendOnlyFloatFaissCollectionState(IIDMappedFloatIndex index) : FloatFaissCollectionState(index)
{
    private readonly HashSet<long> _deletedIds = new();
    private IDSelectorBatch? _deletedBatch;
    private IDSelectorNot? _notDeleted;

    public SearchParameters? ExcludeDeletedParameters { get; private set; }

    public void MarkDeleted(IEnumerable<long> ids)
    {
        int before = _deletedIds.Count;
        _deletedIds.UnionWith(ids);
        if (_deletedIds.Count == before)
            return;

        long[] buffer = ArrayPool<long>.Shared.Rent(_deletedIds.Count);
        IDSelectorBatch? batch = null;
        IDSelectorNot? notDeleted = null;
        try
        {
            _deletedIds.CopyTo(buffer);
            batch = new IDSelectorBatch(buffer.AsSpan(0, _deletedIds.Count));
            notDeleted = new IDSelectorNot(batch);
            var parameters = new SearchParameters(notDeleted);

            DisposeSelectors();
            _deletedBatch = batch;
            _notDeleted = notDeleted;
            ExcludeDeletedParameters = parameters;
        }
        catch
        {
            notDeleted?.Dispose();
            batch?.Dispose();
            throw;
        }
        finally
        {
            ArrayPool<long>.Shared.Return(buffer);
        }
    }

    protected override void DisposeCore() => DisposeSelectors();

    private void DisposeSelectors()
    {
        ExcludeDeletedParameters?.Dispose();
        _notDeleted?.Dispose();
        _deletedBatch?.Dispose();
        ExcludeDeletedParameters = null;
        _notDeleted = null;
        _deletedBatch = null;
    }
}