using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Linq.Expressions;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Faiss.Exceptions;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Microsoft.Extensions.VectorData.ProviderServices;

namespace Faiss.VectorData;

public sealed class FaissCollection<TKey, TRecord> : VectorStoreCollection<TKey, TRecord>
    where TKey : notnull
    where TRecord : class
{
    private readonly FaissVectorStore _store;
    private readonly CollectionModel _model;
    private readonly FaissCollectionOptions _options;
    private readonly VectorStoreCollectionMetadata _metadata;

    private readonly string _indexKind;
    private readonly string _distanceFunction;
    private readonly Dictionary<string, Type> _dataTypes;
    private readonly string _filterLayoutKey;

    // The last state that was found to match this definition, so that not every operation has to compare them again
    private FaissCollectionState? _matchingState;

    public override string Name { get; }

    public FaissCollection(FaissVectorStore store, string name, FaissCollectionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        _store = store;
        _options = options?.Clone() ?? new FaissCollectionOptions();
        Name = name;

        IEmbeddingGenerator? generator = _options.Definition?.EmbeddingGenerator ?? _options.EmbeddingGenerator ?? store.DefaultEmbeddingGenerator;
        _model = typeof(TRecord) == typeof(Dictionary<string, object?>)
            ? new FaissModelBuilder().BuildDynamic(_options.Definition ?? throw new ArgumentException("A dynamic collection requires a definition.", nameof(options)), generator)
            : new FaissModelBuilder().Build(typeof(TRecord), typeof(TKey), _options.Definition, generator);

        _indexKind = _model.VectorProperty.IndexKind ?? FaissMapping.DefaultIndexKind;
        _distanceFunction = FaissMapping.GetDistanceFunction(_model.VectorProperty);
        _dataTypes = _model.DataProperties.ToDictionary(property => property.StorageName, property => property.Type);
        _filterLayoutKey = BuildFilterLayoutKey(_model);

        _metadata = new VectorStoreCollectionMetadata
        {
            VectorStoreSystemName = "faiss",
            CollectionName = name,
        };
    }

    public override Task<bool> CollectionExistsAsync(CancellationToken cancellationToken = default)
        => _store.CollectionExistsAsync(Name, cancellationToken);

    public override Task EnsureCollectionExistsAsync(CancellationToken cancellationToken = default)
    {
        if (cancellationToken.IsCancellationRequested)
            return Task.FromCanceled(cancellationToken);

        var state = _store.GetOrAddState(Name, () =>
        {
            try
            {
                return FaissCollectionState.Create(_indexKind, _distanceFunction, _model.VectorProperty.Dimensions, _model.KeyProperty.Type, _dataTypes, _options);
            }
            catch (FaissException exception)
            {
                throw Wrap(exception, "EnsureCollectionExists");
            }
        });

        ThrowIfDefinitionsDiffer(state);
        return Task.CompletedTask;
    }

    public override Task EnsureCollectionDeletedAsync(CancellationToken cancellationToken = default)
        => _store.EnsureCollectionDeletedAsync(Name, cancellationToken);

    public override Task UpsertAsync(TRecord record, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);
        return UpsertAsync([record], cancellationToken);
    }

    public override async Task UpsertAsync(IEnumerable<TRecord> records, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(records);
        cancellationToken.ThrowIfCancellationRequested();

        GetState();

        int batchSize = Math.Min(_options.BatchSize, Math.Max(1, Array.MaxLength / _model.VectorProperty.Dimensions));
        foreach (var chunk in records.Chunk(batchSize))
        {
            cancellationToken.ThrowIfCancellationRequested();

            object[] chunkKeys = new object[chunk.Length];
            var lastIndexByKey = new Dictionary<object, int>(chunk.Length);
            for (int i = 0; i < chunk.Length; i++)
            {
                ArgumentNullException.ThrowIfNull(chunk[i], nameof(records));
                chunkKeys[i] = GetOrGenerateKey(chunk[i]);
                lastIndexByKey[chunkKeys[i]] = i;
            }

            TRecord[] batch = chunk;
            object[] keys = chunkKeys;
            if (lastIndexByKey.Count < chunk.Length)
            {
                batch = new TRecord[lastIndexByKey.Count];
                keys = new object[lastIndexByKey.Count];
                int n = 0;
                for (int i = 0; i < chunk.Length; i++)
                {
                    if (lastIndexByKey[chunkKeys[i]] != i)
                        continue;
                    batch[n] = chunk[i];
                    keys[n++] = chunkKeys[i];
                }
            }

            Array[] vectors = await GetVectorsAsync(batch, keys, cancellationToken).ConfigureAwait(false);

            var data = new Dictionary<string, object?>[batch.Length];
            for (int i = 0; i < batch.Length; i++)
            {
                data[i] = new Dictionary<string, object?>(_model.DataProperties.Count);
                foreach (var property in _model.DataProperties)
                    data[i][property.StorageName] = CopyIfMutable(property.GetValueAsObject(batch[i]));
            }

            var state = EnterWriteLock();
            try
            {
                state.Upsert(keys, vectors, data);
            }
            catch (FaissException exception)
            {
                throw Wrap(exception, "Upsert");
            }
            finally
            {
                state.ExitWriteLock();
            }
        }
    }

    private async Task<Array[]> GetVectorsAsync(TRecord[] records, object[] keys, CancellationToken cancellationToken)
    {
        var vectorProperty = _model.VectorProperty;
        var vectors = new Array[records.Length];

        if (!_model.EmbeddingGenerationRequired)
        {
            for (int i = 0; i < records.Length; i++)
                vectors[i] = ToFaissVector(vectorProperty.GetValueAsObject(records[i]), keys[i]);
            return vectors;
        }

        IReadOnlyList<Embedding> embeddings = await vectorProperty
            .GenerateEmbeddingsAsync(records.Select(record => vectorProperty.GetValueAsObject(record)), cancellationToken)
            .ConfigureAwait(false);

        for (int i = 0; i < records.Length; i++)
            vectors[i] = ToFaissVector(embeddings[i], keys[i]);

        return vectors;
    }

    public override Task DeleteAsync(TKey key, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(key);
        return DeleteAsync([key], cancellationToken);
    }

    public override Task DeleteAsync(IEnumerable<TKey> keys, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(keys);

        if (cancellationToken.IsCancellationRequested)
            return Task.FromCanceled(cancellationToken);

        object[] keysToDelete = keys.Select(key =>
        {
            ArgumentNullException.ThrowIfNull(key, nameof(keys));
            return (object)key;
        }).ToArray();

        var state = EnterWriteLock();
        try
        {
            state.Delete(keysToDelete);
        }
        catch (FaissException exception)
        {
            throw Wrap(exception, "Delete");
        }
        finally
        {
            state.ExitWriteLock();
        }

        return Task.CompletedTask;
    }

    public override async IAsyncEnumerable<VectorSearchResult<TRecord>> SearchAsync<TInput>(TInput searchValue, int top, VectorSearchOptions<TRecord>? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(searchValue);
        ArgumentOutOfRangeException.ThrowIfLessThan(top, 1);
        cancellationToken.ThrowIfCancellationRequested();

        options ??= new();
        ThrowIfVectorsUnavailable(options.IncludeVectors);

        var vectorProperty = _model.GetVectorPropertyOrSingle(options);

        Func<TRecord, bool>? predicate = options.Filter is null ? null : CompileFilter(options.Filter);
        object queryVector = searchValue;

        if (!IsVector(searchValue))
        {
            if (vectorProperty.EmbeddingGenerationDispatcher is null)
                throw new NotSupportedException(VectorDataStrings.InvalidSearchInputAndNoEmbeddingGeneratorWasConfigured(searchValue.GetType(), FaissModelBuilder.SupportedVectorTypes));

            GetState();
            queryVector = await vectorProperty.GenerateEmbeddingAsync(searchValue, cancellationToken).ConfigureAwait(false);
        }

        Array query = ToFaissVector(queryVector);

        List<VectorSearchResult<TRecord>> result = new();

        var state = EnterReadLock();
        try
        {
            bool higherIsBetter = state.DistanceFunction is DistanceFunction.CosineSimilarity or DistanceFunction.DotProductSimilarity;
            HashSet<long>? allowedIds = null;
            if (predicate is not null)
            {
                allowedIds = new HashSet<long>();
                foreach (var (id, stored) in state.Records)
                {
                    if (predicate(GetFilterRecord(state, id, stored)))
                        allowedIds.Add(id);
                }
            }

            int candidates = allowedIds?.Count ?? state.Records.Count;
            if (options.Skip < candidates)
            {
                int count = (int)Math.Min((long)top + options.Skip, candidates);

                float[] distances = ArrayPool<float>.Shared.Rent(count);
                long[] labels = ArrayPool<long>.Shared.Rent(count);
                try
                {
                    int found = state.Search(query, allowedIds, _options, distances.AsSpan(0, count), labels.AsSpan(0, count));

                    for (int i = options.Skip; i < found; i++)
                    {
                        float score = FaissMapping.PreProcessIndexSearchResult(state.DistanceFunction, distances[i]);

                        if (options.ScoreThreshold is not null && (higherIsBetter ? score < options.ScoreThreshold : score > options.ScoreThreshold))
                            break; // As results are sorted, nothing after this one will pass either

                        result.Add(new VectorSearchResult<TRecord>(ToRecord(state, labels[i], options.IncludeVectors), score));
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(distances);
                    ArrayPool<long>.Shared.Return(labels);
                }
            }
        }
        catch (FaissException exception)
        {
            throw Wrap(exception, "Search");
        }
        finally
        {
            state.ExitReadLock();
        }

        foreach (var vectorSearchResult in result)
            yield return vectorSearchResult;
    }

    public override Task<TRecord?> GetAsync(TKey key, RecordRetrievalOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(key);

        if (cancellationToken.IsCancellationRequested)
            return Task.FromCanceled<TRecord?>(cancellationToken);

        ThrowIfVectorsUnavailable(options?.IncludeVectors ?? false);

        var state = EnterReadLock();
        try
        {
            TRecord? record = state.KeyToId.TryGetValue(key, out long id)
                ? ToRecord(state, id, options?.IncludeVectors ?? false)
                : null;

            return Task.FromResult(record);
        }
        catch (FaissException exception)
        {
            throw Wrap(exception, "Get");
        }
        finally
        {
            state.ExitReadLock();
        }
    }

    public override async IAsyncEnumerable<TRecord> GetAsync(IEnumerable<TKey> keys, RecordRetrievalOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(keys);
        cancellationToken.ThrowIfCancellationRequested();

        bool includeVectors = options?.IncludeVectors ?? false;
        ThrowIfVectorsUnavailable(includeVectors);

        TKey[] keyArray = keys.Select(key =>
        {
            ArgumentNullException.ThrowIfNull(key, nameof(keys));
            return key;
        }).ToArray();

        List<TRecord> results = new(keyArray.Length);

        var state = EnterReadLock();
        try
        {
            foreach (TKey key in keyArray)
            {
                if (state.KeyToId.TryGetValue(key, out long id))
                    results.Add(ToRecord(state, id, includeVectors));
            }
        }
        catch (FaissException exception)
        {
            throw Wrap(exception, "Get");
        }
        finally
        {
            state.ExitReadLock();
        }

        foreach (TRecord record in results)
            yield return record;
    }

    public override async IAsyncEnumerable<TRecord> GetAsync(Expression<Func<TRecord, bool>> filter, int top, FilteredRecordRetrievalOptions<TRecord>? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(filter);
        ArgumentOutOfRangeException.ThrowIfLessThan(top, 1);
        cancellationToken.ThrowIfCancellationRequested();

        options ??= new();
        ThrowIfVectorsUnavailable(options.IncludeVectors);

        Func<TRecord, bool> predicate = CompileFilter(filter);
        (Func<TRecord, object?> Selector, bool Ascending)[]? orderBy = options.OrderBy is null
            ? null
            : options.OrderBy(new()).Values
                .Select(sort => (sort.PropertySelector.Compile(), sort.Ascending))
                .ToArray();

        List<TRecord> results;

        var state = EnterReadLock();
        try
        {
            IEnumerable<(long Id, TRecord Record)> matches = state.Records
                .Select(entry => (Id: entry.Key, Record: GetFilterRecord(state, entry.Key, entry.Value)))
                .Where(match => predicate(match.Record));

            if (orderBy is { Length: > 0 })
            {
                IOrderedEnumerable<(long Id, TRecord Record)>? ordered = null;

                foreach (var (selector, ascending) in orderBy)
                {
                    ordered = (ordered, ascending) switch
                    {
                        (null, true) => matches.OrderBy(match => selector(match.Record)),
                        (null, false) => matches.OrderByDescending(match => selector(match.Record)),
                        (_, true) => ordered.ThenBy(match => selector(match.Record)),
                        (_, false) => ordered.ThenByDescending(match => selector(match.Record)),
                    };
                }

                matches = ordered!;
            }
            else
                matches = matches.OrderBy(match => match.Id);

            results = matches
                .Skip(options.Skip)
                .Take(top)
                .Select(match => ToRecord(state, match.Id, options.IncludeVectors))
                .ToList();
        }
        catch (FaissException exception)
        {
            throw Wrap(exception, "Get");
        }
        finally
        {
            state.ExitReadLock();
        }

        foreach (var result in results)
            yield return result;
    }

    /// <summary>Completes when no IVF training is running anymore.</summary>
    internal Task Training => _store.TryGetState(Name, out var state) ? state.Training : Task.CompletedTask;

    private FaissCollectionState GetState()
    {
        if (!_store.TryGetState(Name, out var state))
            throw new VectorStoreException($"Collection '{Name}' does not exist. Call EnsureCollectionExistsAsync first.");

        ThrowIfDefinitionsDiffer(state);
        return state;
    }

    private FaissCollectionState EnterReadLock()
    {
        while (true)
        {
            var state = GetState();
            state.EnterReadLock();

            if (!state.IsDisposed)
                return state;

            state.ExitReadLock();
        }
    }

    private FaissCollectionState EnterWriteLock()
    {
        while (true)
        {
            var state = GetState();
            state.EnterWriteLock();

            if (!state.IsDisposed)
                return state;

            state.ExitWriteLock();
        }
    }

    private void ThrowIfDefinitionsDiffer(FaissCollectionState state)
    {
        if (ReferenceEquals(state, _matchingState))
            return;

        var vector = _model.VectorProperty;

        if (state.Dimensions != vector.Dimensions)
            throw new VectorStoreException($"Collection '{Name}' already exists with {state.Dimensions} dimensions, but this record type declares {vector.Dimensions}.");

        if (state is BinaryFaissCollectionState != FaissMapping.IsBinary(vector.EmbeddingType))
            throw new VectorStoreException($"Collection '{Name}' already exists with distance function '{state.DistanceFunction}', which cannot be used with vectors of type '{vector.EmbeddingType.Name}'.");

        if (state.IndexKind != _indexKind || state.DistanceFunction != _distanceFunction)
            throw new VectorStoreException($"Collection '{Name}' already exists with index kind '{state.IndexKind}' and distance function '{state.DistanceFunction}', but this record type declares '{_indexKind}' and '{_distanceFunction}'.");

        if (state.KeyType != _model.KeyProperty.Type)
            throw new VectorStoreException($"Collection '{Name}' already exists with keys of type '{state.KeyType}', but this record type declares '{_model.KeyProperty.Type}'.");

        foreach (string name in state.DataTypes.Keys.Union(_dataTypes.Keys))
        {
            Type? existing = state.DataTypes.GetValueOrDefault(name);
            Type? declared = _dataTypes.GetValueOrDefault(name);
            if (existing != declared)
                throw new VectorStoreException($"Collection '{Name}' already exists with {Describe(existing)} data property '{name}', but this record type declares {Describe(declared)}.");
        }

        _matchingState = state;

        static string Describe(Type? type) => type is null ? "no" : $"a '{type}'";
    }

    private void ThrowIfVectorsUnavailable(bool includeVectors)
    {
        if (includeVectors && _model.EmbeddingGenerationRequired)
            throw new NotSupportedException(VectorDataStrings.IncludeVectorsNotSupportedWithEmbeddingGeneration);
    }

    private static Func<TRecord, bool> CompileFilter(Expression<Func<TRecord, bool>> filter)
    {
        Func<TRecord, bool> predicate = ((Expression<Func<TRecord, bool>>)new ListEqualityVisitor().Visit(filter)).Compile();

        if (typeof(TRecord) != typeof(Dictionary<string, object?>))
            return predicate;

        return record =>
        {
            try
            {
                return predicate(record);
            }
            catch (KeyNotFoundException exception)
            {
                throw new InvalidOperationException("The filter uses a property which is not part of the collection definition.", exception);
            }
        };
    }

    private object GetOrGenerateKey(TRecord record)
    {
        var keyProperty = _model.KeyProperty;
        object? key = keyProperty.GetValueAsObject(record);

        bool isUnset = key is null || key is Guid guid && guid == Guid.Empty;

        if (isUnset && keyProperty.IsAutoGenerated && keyProperty.Type == typeof(Guid))
        {
            key = Guid.NewGuid();
            keyProperty.SetValueAsObject(record, key);
        }

        return key ?? throw new ArgumentException("The record's key must not be null.");
    }

    private bool IsVector(object value) => FaissMapping.IsBinary(_model.VectorProperty.EmbeddingType)
        ? value is ReadOnlyMemory<byte> or byte[] or Embedding<byte>
        : value is ReadOnlyMemory<float> or float[] or Embedding<float>;

    /// <param name="key">The key of the record the vector belongs to, or null for a search. Only used for error messages.</param>
    /// <returns>A copy of the vector, either as float[] or byte[].</returns>
    private Array ToFaissVector(object? value, object? key = null)
    {
        if (value is null)
            throw new ArgumentException($"The vector{OfRecord()} must not be null.");

        if (!IsVector(value))
            throw new NotSupportedException($"Unsupported vector type '{value.GetType().Name}'{OfRecord()} for a collection with {_model.VectorProperty.EmbeddingType.Name} vectors.");

        Array vector = value switch
        {
            ReadOnlyMemory<float> m => m.ToArray(),
            float[] a => a.AsSpan().ToArray(),
            Embedding<float> e => e.Vector.ToArray(),
            ReadOnlyMemory<byte> m => m.ToArray(),
            byte[] a => a.AsSpan().ToArray(),
            Embedding<byte> e => e.Vector.ToArray(),
            _ => throw new UnreachableException(),
        };

        if (vector.Length != _model.VectorProperty.Dimensions)
            throw new ArgumentException($"Expected a vector with {_model.VectorProperty.Dimensions} dimensions, got {vector.Length}{OfRecord()}.{(vector is byte[] ? " For byte vectors, one dimension is one byte and not one bit." : "")}");

        // Such a vector is never found, and it makes the training of an IVF index fail
        if (vector is float[] floats && !IsFinite(floats))
            throw new ArgumentException($"The vector{OfRecord()} must not contain NaN or infinity.");

        return vector;

        string OfRecord() => key is null ? "" : $" of the record with key '{key}'";
    }

    private static bool IsFinite(ReadOnlySpan<float> vector)
    {
        // Zero times any number is zero, but NaN for NaN and infinity. NaN then stays in the sum.
        var sums = Vector<float>.Zero;
        int i = 0;
        for (; i <= vector.Length - Vector<float>.Count; i += Vector<float>.Count)
            sums += new Vector<float>(vector[i..]) * 0f;

        float sum = Vector.Sum(sums);
        for (; i < vector.Length; i++)
            sum += vector[i] * 0f;

        return sum == 0f;
    }

    /// <summary>Keeps later changes to a list outside the store from changing the stored record and the other way around.</summary>
    private static object? CopyIfMutable(object? value) => value switch
    {
        string[] array => array.Clone(),
        List<string> list => new List<string>(list),
        _ => value,
    };

    private static string BuildFilterLayoutKey(CollectionModel model)
    {
        var parts = new List<string>(model.DataProperties.Count + 1)
        {
            $"K:{model.KeyProperty.ModelName.Length}:{model.KeyProperty.ModelName}",
        };

        foreach (var property in model.DataProperties.OrderBy(property => property.StorageName, StringComparer.Ordinal))
            parts.Add($"D:{property.StorageName.Length}:{property.StorageName}={property.ModelName.Length}:{property.ModelName}");

        return string.Join('|', parts);
    }

    /// <summary>
    /// The record without its vector, only for filtering and sorting. It is shared between searches, so callers must never get to see it.
    /// Searches may build it at the same time, in which case any of the equal records is kept.
    /// </summary>
    private TRecord GetFilterRecord(FaissCollectionState state, long id, StoredRecord stored)
    {
        if (stored.FilterRecord is { } cached && cached.Record is TRecord existing && cached.LayoutKey == _filterLayoutKey)
            return existing;

        TRecord record = ToRecord(state, id, includeVectors: false);
        stored.FilterRecord = new CachedFilterRecord(_filterLayoutKey, record);
        return record;
    }

    private TRecord ToRecord(FaissCollectionState state, long id, bool includeVectors)
    {
        StoredRecord stored = state.Records[id];
        TRecord record = _model.CreateRecord<TRecord>();

        _model.KeyProperty.SetValueAsObject(record, stored.Key);

        foreach (var property in _model.DataProperties)
            if (stored.Data.TryGetValue(property.StorageName, out object? value))
                property.SetValueAsObject(record, CopyIfMutable(value));

        if (includeVectors)
        {
            var vectorProperty = _model.VectorProperty;
            Type type = Nullable.GetUnderlyingType(vectorProperty.Type) ?? vectorProperty.Type;

            object value = state.GetVector(id) switch
            {
                float[] vector when type == typeof(ReadOnlyMemory<float>) => new ReadOnlyMemory<float>(vector),
                float[] vector when type == typeof(Embedding<float>) => new Embedding<float>(vector),
                byte[] vector when type == typeof(ReadOnlyMemory<byte>) => new ReadOnlyMemory<byte>(vector),
                byte[] vector when type == typeof(Embedding<byte>) => new Embedding<byte>(vector),
                var vector => vector,
            };

            vectorProperty.SetValueAsObject(record, value);
        }

        return record;
    }

    private VectorStoreException Wrap(FaissException exception, string operationName)
        => new("Call to vector store failed.", exception)
        {
            VectorStoreSystemName = _metadata.VectorStoreSystemName,
            CollectionName = Name,
            OperationName = operationName,
        };

    public override object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        if (serviceKey is not null) 
            return null;

        if (serviceType == typeof(VectorStoreCollectionMetadata)) 
            return _metadata;
        
        return serviceType.IsInstanceOfType(this) 
            ? this 
            : null;
    }
}